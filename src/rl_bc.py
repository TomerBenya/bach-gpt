"""Filtered behaviour cloning: supervised training on the best base-model sample per caption.

The cheap alternative to RL. From the same scored samples DPO uses (rl_generate.py on the
TRAIN split), keep the highest-reward sample of each caption if it is valid and scores at
least --min-reward, and maximise its likelihood. No negatives, no new rollouts.

  python src/rl_bc.py --data runs/dpo_data/samples.pt --lr 3e-5 --out runs/bc_s0

With --init-ckpt the training starts from another policy instead of the base model. That is one round of expert iteration:
sample from a trained policy (rl_generate.py --policy-ckpt), clone its best pieces into it, and continue with GRPO.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

import rl_common as C
import rl_policy as P
from rl_dpo import pad_steps


def select_best(data, top: int = 1, min_reward: float = 0.5):
    """[(caption, steps, reward)]: up to `top` valid samples per caption with reward >= min_reward."""
    groups = {}
    for r in data["records"]:
        groups.setdefault(r["prompt"], []).append(r)
    out = []
    for i, rs in groups.items():
        rs = [r for r in rs if r["scores"]["valid"] >= 1 and r["scores"]["reward"] >= min_reward]
        rs.sort(key=lambda r: -r["scores"]["reward"])
        out += [(data["prompts"][i][0], r["steps"], r["scores"]["reward"]) for r in rs[:top]]
    return out


def main():
    p = C.add_model_args(argparse.ArgumentParser())
    p.add_argument("--data", required=True)
    p.add_argument("--top", type=int, default=1, help="samples kept per caption")
    p.add_argument("--min-reward", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--init-ckpt", default=None, help="start from this policy instead of the base model")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    C.seed_all(a.seed)
    dev = C.pick_device()
    out = Path(a.out)
    log = C.JsonlLogger(out / "log.jsonl")
    comp = P.load_components(a.gpt_ckpt, a.clap_ckpt, a.prefix_ckpt, dev)
    data = C.keep_train_prompts(torch.load(a.data, weights_only=False), a.prompts)
    best = select_best(data, a.top, a.min_reward)
    print(f"[bc] {len(best)} samples, mean reward {sum(b[2] for b in best) / max(1, len(best)):.3f}")
    policy = comp.fresh_policy().eval()          # eval(): no dropout, as in the other methods
    prefix_trained = bool(a.init_ckpt) and P.load_policy_state(policy, a.init_ckpt, dev, comp.projector)
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.0)
    quick_eval = C.make_quick_eval(a, comp, policy, dev, log)

    step = 0
    quick_eval(step)
    for epoch in range(a.epochs):
        random.shuffle(best)
        for s in range(0, len(best) - a.batch + 1, a.batch):
            b = best[s:s + a.batch]
            steps, mask = pad_steps([x[1] for x in b], dev)
            lp = P.sequence_logprob(policy, comp.prefix([x[0] for x in b], dev), steps, mask)
            loss = -lp.sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            step += 1
            if step % a.log_every == 0:
                log.log(step=step, epoch=epoch, loss=loss.item(), grad_norm=float(gn))
            if step % a.eval_every == 0:
                quick_eval(step)
    quick_eval(step)
    ck = {"policy_state_dict": policy.state_dict(), "args": vars(a), "step": step}
    if prefix_trained:                           # the projector the starting policy was trained with stays with it
        ck["prefix_state_dict"] = comp.projector.state_dict()
    torch.save(ck, out / "policy_final.pt")
    quick_eval.close()


if __name__ == "__main__":
    main()
