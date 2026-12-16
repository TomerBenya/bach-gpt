"""GRPO on the public Text2midi model: the reward and the update rule of rl_grpo.py with another policy.

  python src/rl_t2m.py --iters 150 --out runs/t2m_grpo_s0
  python src/text2midi.py --split test --n 8 --policy-ckpt runs/t2m_grpo_s0/policy_final.pt --out runs/eval_t2m_grpo_s0

One action is one REMI token. The model runs with the attention windows it was trained with (see text2midi.py): it
scores better that way and can be sampled with a cache. Only the decoder is trained; the T5 caption encoder stays
frozen, as in the authors' own training. The KL penalty pulls towards the public checkpoint.

A run that was cut short, or paused with --pause-after, continues from <out>/state.pt when it is started again.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import rl_common as C
import rl_grpo as G
import text2midi as T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--prompts-per-iter", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2000, help="tokens per training piece")
    p.add_argument("--eval-len", type=int, default=2000, help="tokens per piece in the evaluation")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--minibatches", type=int, default=2)
    p.add_argument("--micro", type=int, default=4, help="pieces per backward pass; changes memory and speed, not the result")
    p.add_argument("--amp", action="store_true", help="bf16 for the reference and the update; the sampler stays in 32 bit")
    p.add_argument("--eval-every", type=int, default=25, help="0 = never")
    p.add_argument("--save-every", type=int, default=25, help="iterations between two states to continue from")
    p.add_argument("--pause-after", type=int, default=0, help="stop after this iteration and keep the state (0 = run to the end)")
    p.add_argument("--reward-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    final, state = out / "policy_final.pt", out / "state.pt"
    if final.exists():
        print(f"[t2m-grpo] {final} exists, nothing to do")
        return
    C.seed_all(a.seed)
    dev = C.pick_device()
    log = C.JsonlLogger(out / "log.jsonl")
    train, dev_prompts = C.load_prompts(a.prompts, "train"), C.load_prompts(a.prompts, "dev")[:64]
    policy, enc, tok = T.load(device=dev)
    ref = copy.deepcopy(policy)
    for q in ref.parameters():
        q.requires_grad_(False)
    params = [q for q in policy.parameters() if q.requires_grad]
    print(f"[t2m-grpo] {sum(q.numel() for q in params) / 1e6:.0f}M parameters to train, {len(train)} captions", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    cfg = G.GRPOConfig(clip_low=a.clip, clip_high=a.clip, kl_beta=a.kl_beta, minibatches=a.minibatches)
    pool = ProcessPoolExecutor(a.reward_workers)
    B = a.prompts_per_iter * a.group
    everyone = torch.arange(B, device=dev)

    def clock():
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return time.time()

    def generate(prompts, group, max_len):
        """Pieces for the captions, and their scores as they come in: the CPUs work while the GPU goes on."""
        mem, mm = T.encode_captions(enc, tok, [q.caption for q in prompts], dev)
        ro = T.rollout(policy, mem, mm, max_len, group=group)
        targets = [q.target for q in prompts for _ in range(group)]
        return mem, mm, ro, pool.map(T.score_tokens, list(zip(ro.step_lists(), targets)), chunksize=4)

    def quick_eval(it):
        scores, lengths = [], []
        for s in range(0, len(dev_prompts), max(1, B // 4)):
            _, _, ro, scored = generate(dev_prompts[s:s + max(1, B // 4)], 4, a.eval_len)
            scores += [x for _, x in scored]
            lengths += ro.lengths.tolist()
        log.log(iter=it, **C.summarize(scores, "eval_"), eval_length=sum(lengths) / len(lengths))

    first = 1
    if state.exists():
        ck = torch.load(state, map_location=dev, weights_only=True)
        policy.load_state_dict(ck["policy_state_dict"])
        opt.load_state_dict(ck["opt"])
        first = ck["iter"] + 1
        print(f"[t2m-grpo] continuing after iteration {ck['iter']}", flush=True)
    elif a.eval_every:
        quick_eval(0)

    for it in range(first, a.iters + 1):
        C.seed_all(a.seed * 100_003 + it)              # an iteration does not depend on whether the run was interrupted
        t0 = clock()
        batch = random.sample(train, a.prompts_per_iter)
        mem, mm, ro, scored = generate(batch, a.group, a.max_len)
        t1 = clock()

        def logprob(model, i):
            own = i // a.group                         # the caption each piece belongs to
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp):
                return T.token_logprob(model, mem[own], mm[own], ro.steps[i], ro.mask[i])

        with torch.no_grad():
            ref_lp = torch.cat([logprob(ref, i) for i in everyone.split(2 * a.micro)])
        scores = [x for _, x in scored]
        t2 = clock()
        r = torch.tensor([x["reward"] for x in scores], device=dev)
        adv, keep = G.group_advantages(r, a.group)
        st = G.clipped_update(lambda i: logprob(policy, i), ref_lp, ro.logp, ro.mask, adv, opt, params, cfg, a.micro)
        t3 = clock()
        length = float(ro.lengths.float().mean())
        log.log(iter=it, **C.summarize(scores), length=length, entropy_proxy=float(-(ro.logp.sum() / ro.mask.sum())),
                frac_flat_groups=float(1 - keep.float().mean()), **st, kl_per_piece=st["kl"] * length,
                sample_s=t1 - t0, score_s=t2 - t1, update_s=t3 - t2,
                peak_gb=torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0)
        if a.eval_every and it % a.eval_every == 0:
            quick_eval(it)
        if it < a.iters and (it % a.save_every == 0 or it == a.pause_after):
            torch.save({"policy_state_dict": policy.state_dict(), "opt": opt.state_dict(), "iter": it}, out / "state.tmp")
            os.replace(out / "state.tmp", state)       # never a half-written file
            if it == a.pause_after:
                return
    torch.save({"policy_state_dict": policy.state_dict(), "args": vars(a), "iter": a.iters}, final)
    state.unlink(missing_ok=True)
    pool.shutdown()


if __name__ == "__main__":
    main()
