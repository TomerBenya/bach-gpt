"""Move saved samples into the key their caption asks for.

  python src/transpose.py --data runs/dpo_data/samples.pt --out runs/dpo_data_inkey            # CPU

Transposing shifts every pitched note by the same number of semitones. The music stays the same and only the key changes,
so every sample with the right mode (major or minor) becomes a correct example for its caption, also in keys the model
hardly ever plays by itself. Every piece is scored again by the verifier. The output has the format of rl_generate.py, so
rl_bc.py and rl_dpo.py can train on it as it is. With --keep-original the untouched samples stay in the file too, so that
DPO finds its rejected pieces among them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewards as R  # noqa: E402
from compound import N_PITCH_AXIS, SENTINELS, STEP_NOTE  # noqa: E402
from tokenizer import DRUM_VOICE  # noqa: E402

N_PITCH = N_PITCH_AXIS - 1                   # the last id of the pitch axis means "no pitch"


def transpose(steps: Sequence[Sequence[int]], shift: int) -> Optional[List[List[int]]]:
    """All pitched notes moved by `shift` semitones, drums unchanged. None if a note would leave the piano range."""
    out = []
    for s in steps:
        s = list(map(int, s))
        if s[0] == STEP_NOTE and s[5] != DRUM_VOICE:
            if s[1] == SENTINELS[1]:
                raise ValueError("a note without a pitch: these samples are from before the sampler was fixed (see rl_policy.py)")
            s[1] += shift
            if not 0 <= s[1] < N_PITCH:
                return None
        out.append(s)
    return out


def into_key(steps, target: R.Target) -> Optional[List[List[int]]]:
    """The piece moved to the target's tonic by the shortest way, or None if its mode is wrong or it does not fit."""
    a = R.analyze(R.steps_to_midi(steps))
    if a.tonic is None or target.tonic is None or a.minor != target.minor:
        return None
    up = (target.tonic - a.tonic) % 12
    for shift in sorted((up, up - 12), key=abs):
        moved = transpose(steps, shift)
        if moved is not None:
            return moved
    return None


def _job(args):
    steps, target, length = args
    moved = into_key(steps, target)
    return None if moved is None else (moved, dict(R.reward_from_steps(moved, target).as_dict(), length=length))


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="samples.pt of rl_generate.py on the train split")
    p.add_argument("--keep-original", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with Pool(a.workers) as pool:             # started before the data is loaded, so that the workers do not copy it
        d = torch.load(a.data, weights_only=False)
        recs, prompts = d["records"], d["prompts"]
        res = list(pool.imap(_job, ((r["steps"], prompts[r["prompt"]][1], r["scores"].get("length", len(r["steps"]))) for r in recs),
                             chunksize=64))
    moved = [dict(r, steps=x[0], scores=x[1], transposed=True) for r, x in zip(recs, res) if x is not None]

    def best(records, minor):
        """Mean reward and share of right keys of the best valid sample per caption; captions without one count as 0."""
        top = {}
        for r in records:
            if r["scores"]["valid"] >= 1 and r["scores"]["reward"] > top.get(r["prompt"], {"reward": -1})["reward"]:
                top[r["prompt"]] = r["scores"]
        ids = [i for i, q in enumerate(prompts) if q[1].minor == minor]
        return {"captions": len(ids), "best of N": sum(top[i]["reward"] for i in ids if i in top) / len(ids),
                "best of N in the right key": sum(top[i]["key_exact"] for i in ids if i in top) / len(ids)}

    summary = {"data": a.data, "samples": len(recs), "moved into the right key": len(moved) / len(recs),
               "exact key after moving": sum(r["scores"]["key_exact"] for r in moved) / max(1, len(moved)),
               "captions with at least one": len({r["prompt"] for r in moved if r["scores"]["valid"] >= 1}) / len(prompts)}
    for name, part in (("as sampled", recs), ("transposed", moved)):
        summary[name] = {"major": best(part, False), "minor": best(part, True)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"args": dict(d["args"], transposed_from=a.data), "prompts": prompts,
                "records": moved + (recs if a.keep_original else [])}, out / "samples.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
