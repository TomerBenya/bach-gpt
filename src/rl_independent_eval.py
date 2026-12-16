"""Re-score saved eval samples with checks the RL reward never saw.

  python src/rl_independent_eval.py --drop splits/test_leaked.txt runs/base_eval_t1 runs/eval_p1_grpo_s0 ...

1. CLAP text-MIDI agreement (a learned judge, frozen, never used as a reward
   in GRPO): cosine(caption, piece), and caption retrieval R@1 / R@5: does the
   piece pick out its own caption among all captions in the run?
   This is our own CLAP model, which also conditions the policy. audio_eval.py
   has the stronger check, LAION-CLAP on rendered audio.
2. Key under a DIFFERENT key-finding method (Krumhansl-Kessler profiles; the
   reward used Aarden-Essen), so the key gain isn't an artifact of one detector.

Writes <run>/independent.json (compare.py reads it) and prints one table across runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewards as R  # noqa: E402
import rl_common as C  # noqa: E402
import rl_policy as P  # noqa: E402
from compound import N_AXES, SENTINELS, STEP_BOS, STEP_PAD  # noqa: E402

KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def kk_key(pm):
    hist = np.zeros(12)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            hist[n.pitch % 12] += max(n.end - n.start, 1e-3)
    if np.count_nonzero(hist) < 2:
        return None, None
    best = (-2.0, None, None)
    for t in range(12):
        for minor, prof in ((False, KK_MAJOR), (True, KK_MINOR)):
            r = np.corrcoef(hist, np.roll(prof, t))[0, 1]
            if not np.isnan(r) and r > best[0]:
                best = (r, t, minor)
    return best[1], best[2]


def kk_exact(job) -> float:
    steps, tonic, minor = job
    return float(kk_key(R.steps_to_midi(steps)) == (tonic, minor))


def to_clap_input(step_lists, max_len, device):
    """Prepend BOS (as in training data), pad with PAD steps, truncate to max_len."""
    bos = list(SENTINELS); bos[0] = STEP_BOS
    pad = list(SENTINELS); pad[0] = STEP_PAD
    seqs = [[bos] + [list(map(int, s)) for s in st][: max_len - 1] for st in step_lists]
    T = max(len(s) for s in seqs)
    return torch.tensor([s + [pad] * (T - len(s)) for s in seqs], dtype=torch.long, device=device)


@torch.no_grad()
def clap_scores(clap, captions_per_sample, unique_captions, step_lists, device, batch=64):
    """Per sample: cosine with its own caption, own caption ranked first, own caption among the first five."""
    text = F.normalize(clap.text_projection(clap.encode_text(unique_captions, device)), dim=-1)
    max_len = clap.midi_encoder.config.block_size
    idx = {c: i for i, c in enumerate(unique_captions)}
    cos, r1, r5 = [], [], []
    for s in range(0, len(step_lists), batch):
        x = to_clap_input(step_lists[s:s + batch], max_len, device)
        m = F.normalize(clap.midi_projection(clap.encode_midi(x)), dim=-1)
        sims = m @ text.T                                   # (b, n_captions)
        for j, cap in enumerate(captions_per_sample[s:s + batch]):
            k = idx[cap]
            cos.append(float(sims[j, k]))
            rank = int((sims[j] > sims[j, k]).sum())
            r1.append(float(rank < 1))
            r5.append(float(rank < 5))
    return cos, r1, r5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--drop", type=Path, help="file with leaked locations to leave out (splits/test_leaked.txt)")
    p.add_argument("--per-prompt", type=int, default=4, help="samples per caption")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()
    drop = set(a.drop.read_text().split()) if a.drop else set()
    dev = C.pick_device()
    comp = P.load_components("hf_ckpt/checkpoints/compound_best.pt",
                             "hf_ckpt/checkpoints/clap_compound_best.pt",
                             "hf_ckpt/checkpoints/prefix_projector_best.pt", dev)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for run in a.runs:
            data = torch.load(run / "samples.pt", map_location="cpu", weights_only=False)
            prompts, taken, recs = data["prompts"], {}, []
            for r in data["records"]:
                k = r["prompt"]
                if prompts[k][2] not in drop and taken.get(k, 0) < a.per_prompt:
                    taken[k] = taken.get(k, 0) + 1
                    recs.append(r)
            caps = [prompts[r["prompt"]][0] for r in recs]
            targets = [prompts[r["prompt"]][1] for r in recs]
            steps = [r["steps"] for r in recs]
            uniq = list(dict.fromkeys(caps))
            cos, r1, r5 = clap_scores(comp.clap, caps, uniq, steps, dev)
            kk = list(pool.map(kk_exact, [(s, t.tonic, t.minor) for s, t in zip(steps, targets)], chunksize=16))
            valid = [k for k, r in zip(kk, recs) if r["scores"]["valid"]]
            out = {"run": run.name, "n": len(recs), "n_captions": len(uniq),
                   "clap_cos": float(np.mean(cos)), "clap_R@1": float(np.mean(r1)), "clap_R@5": float(np.mean(r5)),
                   "key_exact_KK": float(np.mean(kk)), "key_exact_KK_valid_only": float(np.mean(valid)) if valid else 0.0,
                   "chance_R@1": 1 / len(uniq), "chance_R@5": min(1.0, 5 / len(uniq))}
            rows.append(out)
            print(json.dumps(out), flush=True)
            per_sample = [{"location": prompts[r["prompt"]][2], "own_clap": round(c, 4), "own_top1": t, "key_kk": k}
                          for r, c, t, k in zip(recs, cos, r1, kk)]
            (run / "independent.json").write_text(json.dumps(dict(out, rows=per_sample)))
    print("\nrun                         CLAP cos  R@1    R@5    key(KK)")
    for o in rows:
        print(f"{o['run']:28s} {o['clap_cos']:.3f}    {o['clap_R@1']:.3f}  {o['clap_R@5']:.3f}  {o['key_exact_KK']:.3f}")
    print(f"(chance R@1 = {rows[0]['chance_R@1']:.3f}, R@5 = {rows[0]['chance_R@5']:.3f})")


if __name__ == "__main__":
    main()
