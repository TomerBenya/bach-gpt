"""Where does the time of a GRPO iteration go, and are sampler and trainer consistent on this device?

  python src/bench_rl.py --out runs/bench.json

Prints seconds per part (sampling, scoring, update) for a few batch sizes, with exact and with TF32 matrix
products, and the largest gap between the log-probabilities recorded while sampling and the ones the
update computes for the same steps. The importance ratio starts at exp(gap), so the gap must stay far
below the clip range (0.2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import rl_common as C
import rl_grpo as G
import rl_policy as P


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def main():
    p = C.add_model_args(argparse.ArgumentParser())
    p.add_argument("--batches", default="128,512,1024")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out")
    a = p.parse_args()
    C.seed_all(0)
    dev = C.pick_device()
    comp = P.load_components(a.gpt_ckpt, a.clap_ckpt, a.prefix_ckpt, dev)
    prompts = C.load_prompts(a.prompts, "dev")
    policy = comp.fresh_policy().eval()
    pool = C.RewardPool(a.reward_workers)
    rows = []
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for B in (int(b) for b in a.batches.split(",")):
            opt = torch.optim.AdamW(policy.parameters(), lr=0.0, weight_decay=0.0)      # lr 0: timing only
            chunk = [prompts[(i // 8) % len(prompts)] for i in range(B)]
            t = {"sample": 0.0, "score": 0.0, "update": 0.0}
            gap = mean_gap = 0.0
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for rep in range(a.repeats + 1):                          # the first round is a warm-up
                pre = comp.prefix([q.caption for q in chunk], dev)
                t0 = sync()
                ro = P.sample(policy, pre, a.max_steps)
                t1 = sync()
                sc = pool(ro.step_lists(), [q.target for q in chunk])
                t2 = sync()
                adv, _ = G.group_advantages(torch.tensor([s["reward"] for s in sc], device=dev), 8)
                st = G.grpo_update(policy, comp.base_gpt, opt, pre, ro, adv, G.GRPOConfig(minibatches=max(2, B // 64)))
                t3 = sync()
                if rep:
                    for k, v in zip(t, (t1 - t0, t2 - t1, t3 - t2)):
                        t[k] += v / a.repeats
                with torch.no_grad():
                    d = torch.cat([(P.sequence_logprob(policy, pre[i:i + 64], ro.steps[i:i + 64], ro.mask[i:i + 64]) - ro.logp[i:i + 64])
                                   [ro.mask[i:i + 64]].abs() for i in range(0, B, 64)])
                gap, mean_gap = max(gap, float(d.max())), float(d.mean())
            row = {"batch": B, "tf32": tf32, **{k: round(v, 3) for k, v in t.items()}, "total": round(sum(t.values()), 3),
                   "rollouts_per_min": round(60 * B / sum(t.values())), "max_logp_gap": gap, "mean_logp_gap": mean_gap,
                   "clip_frac": st["clip_frac"], "reward": sum(s["reward"] for s in sc) / B,
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev.type == "cuda" else None}
            rows.append(row)
            print("BENCH " + json.dumps(row), flush=True)
    pool.close()
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
