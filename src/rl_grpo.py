"""GRPO with verifiable rewards on the text-conditioned CompoundGPT.

Per iteration: P prompts x G samples from the current policy (temperature 1,
no truncation, so recorded log-probs are exact), score with the verifier,
group-relative advantages, then clipped-surrogate updates + KL to the base.

  python src/rl_grpo.py --out runs/grpo                        # GRPO (Shao et al.)
  python src/rl_grpo.py --adv-norm none --agg token --clip-high 0.28 --out runs/grpo_dapo
                                                               # Dr.GRPO / DAPO-style variants

Options map onto the class readings:
  --adv-norm std|none     std-normalised advantages (GRPO) vs mean-only (Dr. GRPO)
  --agg seq|token         per-sequence mean (GRPO) vs token-level mean (DAPO)
  --clip-high             asymmetric "clip-higher" upper bound (DAPO)
  --drop-flat-groups      skip groups whose rewards are all equal (DAPO dynamic sampling)
  --kl-beta               k3 KL penalty to the base model per step
  --train-prefix          also train the prefix projector (caption -> 8 conditioning
                          tokens); the KL reference stays base GPT + base projector
  --init-ckpt             start from another checkpoint instead of the base model
  --hard 1                captions in keys the policy still misses come more often
  --reward-mode exact_key no half credit for the right tonic in the wrong mode
  --lr-end 0.1            the learning rate falls linearly to this share of --lr

A run that was cut short continues from <out>/state.pt when it is started again.
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from pathlib import Path

import torch

import rl_common as C
import rl_policy as P


@dataclass
class GRPOConfig:
    clip_low: float = 0.2
    clip_high: float = 0.2
    kl_beta: float = 0.02
    agg: str = "token"            # "token" | "seq"
    minibatches: int = 2
    epochs: int = 1
    max_grad_norm: float = 1.0


def group_advantages(rewards: torch.Tensor, G: int, norm: str = "std", eps: float = 1e-6):
    """rewards: (P*G,) laid out prompt-major. Returns (adv, keep) where keep drops flat groups."""
    r = rewards.view(-1, G)
    adv = r - r.mean(1, keepdim=True)
    if norm == "std":
        adv = adv / (r.std(1, keepdim=True) + eps)
    flat = (r.max(1).values - r.min(1).values) < 1e-9
    keep = (~flat).unsqueeze(1).expand_as(r)
    return adv.reshape(-1), keep.reshape(-1)


def clipped_update(policy_lp, ref_lp, old_lp, mask, adv: torch.Tensor, opt, params, cfg: GRPOConfig, micro: int = 0) -> dict:
    """The GRPO update for any policy: clipped surrogate and KL to the reference. Shared with rl_t2m.py.

    policy_lp : idx -> (len(idx), T) log-probs of the sampled actions, WITH grad.
    ref_lp, old_lp, mask : (B, T) log-probs under the frozen reference and at sampling time; which actions are real.
    adv       : (B,) per-sequence advantages.
    micro     : sequences per backward pass, 0 = the whole minibatch. Saves memory; the gradient stays the same.
    """
    stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "ratio_max": 0.0}
    n_updates = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(mask.size(0), device=mask.device)
        for idx in perm.chunk(cfg.minibatches):
            n_steps = mask[idx].sum().clamp(min=1)
            opt.zero_grad()
            for part in idx.split(micro or len(idx)):
                m = mask[part].float()
                new_lp = policy_lp(part)
                ratio = torch.exp(new_lp - old_lp[part])
                A = adv[part].unsqueeze(1)
                surr = torch.minimum(ratio * A, ratio.clamp(1 - cfg.clip_low, 1 + cfg.clip_high) * A)
                d = ref_lp[part] - new_lp
                kl = torch.exp(d) - d - 1                     # k3 estimator, >= 0
                per_step = -(surr - cfg.kl_beta * kl) * m
                if cfg.agg == "token":
                    loss = per_step.sum() / n_steps
                else:
                    loss = (per_step.sum(1) / m.sum(1).clamp(min=1)).sum() / len(idx)
                loss.backward()
                with torch.no_grad():
                    if "logp_gap" not in stats:               # nothing is updated yet: sampler and trainer must agree
                        stats["logp_gap"] = float(((new_lp - old_lp[part]).abs() * m).sum() / m.sum().clamp(min=1))
                    clipped = ((ratio < 1 - cfg.clip_low) | (ratio > 1 + cfg.clip_high)).float()
                    stats["loss"] += loss.item()
                    stats["kl"] += float((kl * m).sum() / n_steps)
                    stats["clip_frac"] += float((clipped * m).sum() / n_steps)
                    stats["ratio_max"] = max(stats["ratio_max"], float((ratio * m).max()))
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            opt.step()
            n_updates += 1
    for k in ("loss", "kl", "clip_frac"):
        stats[k] /= max(n_updates, 1)
    return stats


def grpo_update(policy, ref, opt, prefix, ro: P.Rollout, adv: torch.Tensor,
                cfg: GRPOConfig, prefix_fn=None, ref_prefix=None, params=None, micro: int = 0) -> dict:
    """One GRPO update on a batch of rollouts of our own model. adv: (B,) per-sequence advantages.

    prefix     : (B, K, d) prefixes the rollouts were sampled with.
    prefix_fn  : optional idx -> (b, K, d) prefixes WITH grad, for a trainable
                 projector; defaults to prefix[idx] (frozen projector).
    ref_prefix : prefixes for the frozen reference model; defaults to prefix.
    params     : parameters to gradient-clip; defaults to the policy's.
    """
    with torch.no_grad():
        ref_lp = P.sequence_logprob(ref, prefix if ref_prefix is None else ref_prefix, ro.steps, ro.mask)

    def policy_lp(idx):
        return P.sequence_logprob(policy, prefix[idx] if prefix_fn is None else prefix_fn(idx), ro.steps[idx], ro.mask[idx])

    return clipped_update(policy_lp, ref_lp, ro.logp, ro.mask, adv, opt,
                          list(policy.parameters()) if params is None else params, cfg, micro)


def main():
    p = C.add_model_args(argparse.ArgumentParser())
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--prompts-per-iter", type=int, default=32)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=None)
    p.add_argument("--adv-norm", choices=["std", "none"], default="std")
    p.add_argument("--agg", choices=["token", "seq"], default="token")
    p.add_argument("--minibatches", type=int, default=2)
    p.add_argument("--drop-flat-groups", action="store_true")
    p.add_argument("--reward-mode", choices=C.REWARD_MODES, default="full",
                   help="no_gate = remove the validity gate (reward-hacking ablation)")
    p.add_argument("--train-prefix", action="store_true",
                   help="also train the prefix projector (the caption -> conditioning tokens layer)")
    p.add_argument("--prefix-lr", type=float, default=None, help="projector lr; default = --lr")
    p.add_argument("--init-ckpt", default=None,
                   help="continue from an RL checkpoint (the KL reference stays the base model)")
    p.add_argument("--hard", type=float, default=0.0,
                   help="0 = all captions equally often; 1 = in proportion to how often the policy misses their key")
    p.add_argument("--lr-end", type=float, default=1.0, help="share of the learning rate left at the last iteration")
    p.add_argument("--micro", type=int, default=0, help="pieces per backward pass, 0 = the whole minibatch; saves memory")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=100, help="iterations between two policy files that are kept")
    p.add_argument("--state-every", type=int, default=100, help="iterations between two states to continue from")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    final, state = out / "policy_final.pt", out / "state.pt"
    if final.exists():
        print(f"[grpo] {final} exists, nothing to do")
        return
    C.seed_all(a.seed)
    dev = C.pick_device()
    log = C.JsonlLogger(out / "log.jsonl")
    comp = P.load_components(a.gpt_ckpt, a.clap_ckpt, a.prefix_ckpt, dev)
    train = C.load_prompts(a.prompts, "train")
    captions = C.CaptionSampler(train, a.hard)
    eval_prompts = C.load_prompts(a.prompts, "dev")[:a.eval_captions]
    print(f"[grpo] train prompts={len(train)}")
    policy = comp.fresh_policy().eval()           # eval(): dropout off -> exact ratios
    ref = comp.base_gpt
    proj = copy.deepcopy(comp.projector).eval()   # the policy's projector; comp.projector stays the reference
    prefix_trained = False
    if a.init_ckpt:
        prefix_trained = P.load_policy_state(policy, a.init_ckpt, dev, proj)
        print(f"[grpo] continuing from {a.init_ckpt} (trained projector in checkpoint: {prefix_trained})")
    groups = [{"params": list(policy.parameters()), "lr": a.lr}]
    if a.train_prefix:
        prefix_trained = True
        for q in proj.parameters():
            q.requires_grad_(True)
        groups.append({"params": list(proj.parameters()), "lr": a.prefix_lr or a.lr})
    params = [q for grp in groups for q in grp["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    start_lr = [g["lr"] for g in opt.param_groups]
    cfg = GRPOConfig(clip_low=a.clip, clip_high=a.clip_high or a.clip, kl_beta=a.kl_beta,
                     agg=a.agg, minibatches=a.minibatches)
    pool = C.RewardPool(a.reward_workers)

    def quick_eval(it):
        caps = [pr.caption for pr in eval_prompts for _ in range(4)]
        tg = [pr.target for pr in eval_prompts for _ in range(4)]
        with torch.no_grad():
            pre = proj(comp.text_emb(caps, dev))
        ro = P.sample(policy, pre, a.max_steps)
        scores = pool(ro.step_lists(), tg)
        log.log(iter=it, **C.summarize(scores, "eval_"), **C.key_by_mode(scores, tg, "eval_"),
                eval_length=float(ro.lengths.float().mean()))

    def save(name, it):
        ck = {"policy_state_dict": policy.state_dict(), "args": vars(a), "iter": it}
        if prefix_trained:
            ck["prefix_state_dict"] = proj.state_dict()
        torch.save(ck, out / name)

    first = 1
    if state.exists():
        ck = torch.load(state, map_location=dev, weights_only=True)
        policy.load_state_dict(ck["policy_state_dict"])
        proj.load_state_dict(ck["prefix_state_dict"])
        opt.load_state_dict(ck["opt"])
        captions.right, first = ck["right"], ck["iter"] + 1
        print(f"[grpo] continuing after iteration {ck['iter']}", flush=True)
    else:
        quick_eval(0)
    for it in range(first, a.iters + 1):
        C.seed_all(a.seed * 100_003 + it)              # an iteration does not depend on whether the run was interrupted
        for g, lr in zip(opt.param_groups, start_lr):
            g["lr"] = lr * (1 - (1 - a.lr_end) * (it - 1) / max(a.iters - 1, 1))
        batch = captions.draw(a.prompts_per_iter)
        caps = [pr.caption for pr in batch for _ in range(a.group)]
        tgts = [pr.target for pr in batch for _ in range(a.group)]
        temb = comp.text_emb(caps, dev)             # frozen CLAP text embedding, no grad
        with torch.no_grad():
            pre = proj(temb)                        # what the policy is conditioned on
            ref_pre = comp.projector(temb)          # what the base model is conditioned on
        ro = P.sample(policy, pre, a.max_steps)
        scores = pool(ro.step_lists(), tgts)
        captions.update(batch, [sum(s["key_exact"] for s in scores[i:i + a.group]) / a.group for i in range(0, len(scores), a.group)])
        r = torch.tensor([C.combine(s, a.reward_mode) for s in scores], device=dev)
        adv, keep = group_advantages(r, a.group, a.adv_norm)
        if a.drop_flat_groups and not keep.any():
            st = {"skipped": 1}                    # nothing to learn from; still eval/save below
        else:
            if a.drop_flat_groups:
                idx = keep.nonzero().squeeze(1)
                pre_u, ref_u, temb_u, adv_u = pre[idx], ref_pre[idx], temb[idx], adv[idx]
                ro_u = P.Rollout(ro.steps[idx], ro.mask[idx], ro.logp[idx])
            else:
                pre_u, ref_u, temb_u, adv_u, ro_u = pre, ref_pre, temb, adv, ro
            prefix_fn = (lambda i: proj(temb_u[i])) if a.train_prefix else None
            st = grpo_update(policy, ref, opt, pre_u, ro_u, adv_u, cfg,
                             prefix_fn=prefix_fn, ref_prefix=ref_u, params=params, micro=a.micro)
            if prefix_trained:                     # how far the conditioning has moved from the base
                st["prefix_shift"] = float((pre - ref_pre).norm() / ref_pre.norm().clamp(min=1e-8))
        s = C.summarize(scores)
        log.log(iter=it, **s, **C.key_by_mode(scores, tgts), minor_share=sum(q.target.minor for q in batch) / len(batch),
                train_reward=float(r.mean()), length=float(ro.lengths.float().mean()), lr=opt.param_groups[0]["lr"],
                entropy_proxy=float(-(ro.logp.sum() / ro.mask.sum())),
                frac_flat_groups=float(1 - keep.float().mean()), **st)
        if it % a.eval_every == 0:
            quick_eval(it)
        if it % a.save_every == 0 and it != a.iters:
            save(f"policy_iter{it}.pt", it)
        if it % a.state_every == 0 and it != a.iters:
            torch.save({"policy_state_dict": policy.state_dict(), "prefix_state_dict": proj.state_dict(), "opt": opt.state_dict(),
                        "right": captions.right, "iter": it}, out / "state.tmp")
            os.replace(out / "state.tmp", state)       # never a half-written file
    save("policy_final.pt", a.iters)
    state.unlink(missing_ok=True)
    pool.close()


if __name__ == "__main__":
    main()
