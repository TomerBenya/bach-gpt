"""Results table with confidence intervals, from the per-sample score files of any number of systems.

  python src/compare.py --drop splits/test_leaked.txt --baseline base \\
      base=runs/eval_base  grpo=runs/eval_grpo_s0,runs/eval_grpo_s1,runs/eval_grpo_s2  t2m=runs/t2m_trained

Reads <run>/scores.json.gz (rl_generate.py, text2midi.py) and, where present, <run>/protocol.json.gz
(protocol_eval.py), <run>/audio.json (audio_eval.py) and <run>/independent.json (rl_independent_eval.py).
Leaked captions are dropped here, for every system.

  value +- sd        mean over seeds, and the standard deviation between seeds (training randomness)
  [low, high]        95% interval from resampling captions (which captions happened to be in the test set)
  difference         paired by caption, all seeds pooled, with the same resampling
Frechet audio distances belong to a whole set of pieces, so they have no interval over captions.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

import rl_common as C

N_BOOT = 10000
WHOLE = "(whole run)"               # stands in for the caption in scores that belong to the whole run


def load_run(run: Path, drop: set) -> Dict[str, Dict[str, np.ndarray]]:
    """{metric: {location: per-sample values}} for one run."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    f = run / "scores.json.gz"
    if f.exists():
        d = json.load(gzip.open(f, "rt"))
        for c, rows in d["cols"].items():
            out[c] = {l: np.array(v, float) for l, v in zip(d["location"], rows) if l not in drop}
    loc_of = {}
    f = run / "protocol.json.gz"
    if f.exists():
        for r in json.load(gzip.open(f, "rt"))["rows"]:
            loc_of[r["prompt"]] = r["location"]
            if r["location"] in drop:
                continue
            for k in ("ck", "ckd", "tb", "tbt", "ts_ok"):
                if k in r:
                    out.setdefault(k, {}).setdefault(r["location"], []).append(r[k])
    f = run / "audio.json"
    if f.exists():
        d = json.loads(f.read_text())
        for r in d["rows"]:
            l = loc_of.get(r["prompt"])
            if l and l not in drop:
                out.setdefault("clap", {}).setdefault(l, []).append(r["clap"])
                out.setdefault("clap_top1", {}).setdefault(l, []).append(r["top1"])
        for k in ("fad_vggish", "fad_clap", "fad_vggish_20s", "fad_clap_20s"):
            if k in d:
                out[k] = {WHOLE: [d[k]]}
    f = run / "independent.json"
    if f.exists():
        for r in json.loads(f.read_text()).get("rows", []):
            if r["location"] not in drop:
                for k in ("own_clap", "own_top1", "key_kk"):
                    out.setdefault(k, {}).setdefault(r["location"], []).append(r[k])
    return {m: {l: np.asarray(v, float) for l, v in d.items()} for m, d in out.items()}


def caption_means(runs: List[Dict], metric: str):
    """(locations, seeds x captions matrix of per-caption means), on captions every seed has."""
    ds = [r[metric] for r in runs if metric in r]
    if not ds:
        return [], np.zeros((0, 0))
    locs = [l for l in ds[0] if all(l in d for d in ds)]
    return locs, np.array([[d[l].mean() for l in locs] for d in ds])


def interval(x: np.ndarray, rng) -> tuple:
    """95% bootstrap interval of the mean over captions."""
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    return tuple(np.percentile(x[idx].mean(1), [2.5, 97.5]))


def describe(runs: List[Dict], metric: str, rng) -> Dict:
    locs, m = caption_means(runs, metric)
    if not locs:
        return {}
    per_seed = m.mean(1)
    lo, hi = interval(m.mean(0), rng)
    return {"mean": float(per_seed.mean()), "sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
            "low": float(lo), "high": float(hi), "seeds": len(per_seed), "captions": len(locs)}


def difference(a: List[Dict], b: List[Dict], metric: str, rng) -> Dict:
    la, ma = caption_means(a, metric)
    lb, mb = caption_means(b, metric)
    if not la or not lb:
        return {}
    ia, ib = {l: i for i, l in enumerate(la)}, {l: i for i, l in enumerate(lb)}
    both = [l for l in la if l in ib]
    d = np.array([ma[:, ia[l]].mean() - mb[:, ib[l]].mean() for l in both])
    lo, hi = interval(d, rng)
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi), "captions": len(both)}


def best_of(runs: List[Dict], n: int):
    vals = [C.best_of_n([list(v) for v in r["reward"].values()], ns=(n,)).get(f"best_of_{n}") for r in runs if "reward" in r]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


METRICS = ("reward", "key_exact", "instruments", "valid", "pc_entropy", "ck", "ckd", "tb", "tbt", "ts_ok", "key_kk", "clap", "clap_top1",
           "own_top1", "fad_vggish", "fad_clap", "fad_vggish_20s", "fad_clap_20s", "duration_s", "kl_to_base", "length")
PCT = {"key_exact", "valid", "ck", "ckd", "tb", "tbt", "ts_ok", "key_kk", "clap_top1", "own_top1"}
ONE_DIGIT = PCT | {"kl_to_base", "length", "duration_s"}


def fmt(metric, d):
    if not d:
        return ""
    k = 100 if metric in PCT else 1
    p = 1 if metric in ONE_DIGIT else 3
    return f"{k * d['mean']:.{p}f}" + (f" ± {k * d['sd']:.{p}f}" if d.get("sd") is not None else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("systems", nargs="+", help="name=run[,run...] (one run per seed)")
    p.add_argument("--baseline", help="also print paired differences to this system")
    p.add_argument("--drop", type=Path)
    p.add_argument("--only", type=Path, help="file of locations to restrict to")
    p.add_argument("--metrics", default=",".join(METRICS))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    drop = set(a.drop.read_text().split()) if a.drop and a.drop.exists() else set()
    systems = {}
    for s in a.systems:
        name, runs = s.split("=", 1)
        systems[name] = [load_run(Path(r), drop) for r in runs.split(",")]
    if a.only:
        keep = set(a.only.read_text().split())
        systems = {n: [{m: {l: v for l, v in d.items() if l in keep} for m, d in r.items()} for r in rs] for n, rs in systems.items()}
    rng = np.random.default_rng(0)
    metrics = [m for m in a.metrics.split(",") if any(m in r for rs in systems.values() for r in rs)]
    res = {n: {m: describe(rs, m, rng) for m in metrics} for n, rs in systems.items()}
    for n, rs in systems.items():
        for k in (8, 16):
            res[n][f"best_of_{k}"] = best_of(rs, k)
    print(f"{len(drop)} leaked captions dropped\n")
    print("| System | Seeds | " + " | ".join(metrics) + " | best of 8 |\n|" + "---|" * (len(metrics) + 3))
    for n, r in res.items():
        seeds = max([d.get("seeds", 0) for d in r.values() if isinstance(d, dict)] or [0])
        b = r["best_of_8"]
        print(f"| {n} | {seeds} | " + " | ".join(fmt(m, r[m]) for m in metrics) + f" | {'' if b is None else f'{b:.3f}'} |")
    if a.baseline:
        print(f"\nDifference to {a.baseline}, paired by caption, [95% interval]\n")
        print("| System | " + " | ".join(metrics) + " |\n|" + "---|" * (len(metrics) + 1))
        for n, rs in systems.items():
            if n == a.baseline:
                continue
            cells = []
            for m in metrics:
                d = difference(rs, systems[a.baseline], m, rng)
                res[n].setdefault("difference", {})[m] = d
                k, q = 100 if m in PCT else 1, 1 if m in ONE_DIGIT else 3
                cells.append("" if not d else f"{k * d['mean']:+.{q}f}" + (
                    f" [{k * d['low']:+.{q}f}, {k * d['high']:+.{q}f}]" if d["captions"] > 1 else ""))
            print(f"| {n} | " + " | ".join(cells) + " |")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
