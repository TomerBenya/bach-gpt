"""Which MidiCaps files did the base model train on? Decide it per file from the model itself.

The list of its 10,000 training files is lost: repeating the draw (rebuild_base_list.py) gives files the
model has clearly not seen (loss 3.30 per step against 2.49 stored in the checkpoint for held-back chunks
of its training songs). Two models were trained on that same folder:

    hf_ckpt/checkpoints/compound_best.pt   57M, 20 epochs, train loss 2.15 / validation 2.49   (the base model)
    compound_best.pt                       19M, 10 epochs, train loss 2.97 / validation 2.88

Both find the same music hard, but the larger one has memorised much more of the folder. So the gap
    s = loss(57M) - loss(19M)
is about level for unseen files and much lower for training files, whatever the music is like.

  python src/find_base_files.py score --src data/midicaps/lmd_full --out runs/membership.json.gz
  python src/find_base_files.py decide runs/membership.json.gz --out data/base_files_flagged.txt

score  : the gap for every test caption's file, the first dev candidates, and --random files from all of MidiCaps.
decide : fit two normal distributions to the random files. Nothing tells the fit that 10,000 / 168,385 = 5.9% of
         them are training files, so finding about that share is the check that the test works. Files whose
         probability of being a training file is at least --min-p are written to --out (for make_splits.py).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
BLOCK = 512
CKPTS = {"big": "hf_ckpt/checkpoints/compound_best.pt", "small": "compound_best.pt"}
N_TRAIN_FILES = 10000


def pick_windows(n_steps: int, k: int) -> list:
    """Start positions of up to k non-overlapping 512-step windows spread evenly over the piece."""
    n = max(1, n_steps // BLOCK)
    return [int(i) * BLOCK for i in np.unique(np.linspace(0, n - 1, min(k, n)).round())]


def windows_of_file(args):
    """(windows, BLOCK, 7) int16, short pieces padded; None if the file does not parse or is nearly empty."""
    from compound import SENTINELS, STEP_PAD
    from rebuild_base_list import encode_file
    path, k = args
    x = encode_file(path)
    if x is None or len(x) < 16:
        return None
    pad = np.asarray(SENTINELS, dtype=np.int16).copy()
    pad[0] = STEP_PAD
    starts = pick_windows(len(x), k)
    out = np.tile(pad, (len(starts), BLOCK, 1))
    for w, s in zip(out, starts):
        part = x[s:s + BLOCK]
        w[:len(part)] = part
    return out


def load_model(path: str):
    import torch
    from compound_model import CompoundGPT, CompoundGPTConfig
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = CompoundGPT(CompoundGPTConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["config"].items()}))
    m.load_state_dict(ck["model_state_dict"])
    return m.eval()


def window_losses(model, x) -> list:
    """Loss per step of every window, the same sum over axes the models were trained on."""
    import torch
    from compound_model import compound_loss
    with torch.no_grad():
        logits = model(x[:, :-1])
        return [float(compound_loss([l[i:i + 1] for l in logits], x[i:i + 1, 1:])) for i in range(len(x))]


def score(a):
    import torch
    import make_splits as M
    import rl_common as C
    usable_train, usable_test = C.usable_prompts(a.prompts)
    test = M.original_test_prompts(usable_test)
    dev = M.dev_pool(usable_train, test)[:a.dev]
    groups = [("test", M.file_id(p.location)) for p in test] + [("dev", M.file_id(p.location)) for p in dev]
    by_id = {p.stem: str(p) for p in a.src.rglob("*.mid")}
    taken = {n for _, n in groups}
    rest = sorted(set(by_id) - taken)
    groups += [("random", n) for n in random.Random(5).sample(rest, a.random)]
    print(f"{len(by_id)} files; scoring " + ", ".join(f"{sum(g == k for g, _ in groups)} {k}" for k in ("test", "dev", "random")), flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        wins = list(pool.map(windows_of_file, [(by_id[n], a.windows) for _, n in groups], chunksize=8))
    ok = [i for i, w in enumerate(wins) if w is not None]
    owner = np.concatenate([[i] * len(wins[i]) for i in ok])
    x = np.concatenate([wins[i] for i in ok])
    print(f"tokenized in {time.time() - t0:.0f}s: {len(ok)} files, {len(x)} windows", flush=True)
    rows = [{"group": g, "id": n} for g, n in groups]
    torch.set_num_threads(a.threads)
    for name, ck in CKPTS.items():
        model, t0, losses = load_model(ck), time.time(), []
        for s in range(0, len(x), a.batch):
            losses += window_losses(model, torch.from_numpy(x[s:s + a.batch].astype(np.int64)))
            if (s // a.batch) % 100 == 0:
                print(f"  {name}: {s}/{len(x)} windows, {time.time() - t0:.0f}s", flush=True)
        for i, l in zip(owner, losses):
            rows[i].setdefault(name, []).append(round(l, 4))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "wt") as f:
        json.dump({"files_total": len(by_id), "ckpts": CKPTS, "rows": rows}, f)
    print(f"wrote {a.out}")


def match(a):
    """Second signal: how well the caption matching model (CLAP), trained on the same 10,000 (file, caption) pairs,
    matches each file with its own caption, against the captions of the other files."""
    import torch
    import torch.nn.functional as TF
    import rl_common as C
    import rl_policy as P
    torch.set_num_threads(a.threads)
    d = json.load(gzip.open(a.scores, "rt"))
    rows = [r for r in d["rows"] if r.get("big")]
    caption = {}
    for r in C._iter_midicaps_rows(a.prompts):
        caption[Path(r["location"]).stem] = str(r["caption"]).strip()
    by_id = {p.stem: str(p) for p in a.src.rglob("*.mid")}
    with ProcessPoolExecutor(a.workers) as pool:
        wins = list(pool.map(windows_of_file, [(by_id[r["id"]], a.windows) for r in rows], chunksize=8))
    clap = P.load_components(*(f"hf_ckpt/checkpoints/{n}_best.pt" for n in ("compound", "clap_compound", "prefix_projector")),
                             torch.device("cpu")).clap
    owner = np.concatenate([[i] * len(w) for i, w in enumerate(wins)])
    x = np.concatenate(wins)
    with torch.no_grad():
        text = torch.cat([TF.normalize(clap.text_projection(clap.encode_text([caption[r["id"]] for r in rows[i:i + 256]], torch.device("cpu"))), dim=-1)
                          for i in range(0, len(rows), 256)])
        t0, own, rest = time.time(), [], []
        for s in range(0, len(x), a.batch):
            m = TF.normalize(clap.midi_projection(clap.encode_midi(torch.from_numpy(x[s:s + a.batch].astype(np.int64)))), dim=-1)
            sim = m @ text.T
            k = torch.from_numpy(owner[s:s + a.batch])
            own += sim.gather(1, k[:, None])[:, 0].tolist()
            rest += [[float(v.mean()), float(v.std())] for v in sim]
            if (s // a.batch) % 100 == 0:
                print(f"  {s}/{len(x)} windows, {time.time() - t0:.0f}s", flush=True)
    for i, o, (mu, sd) in zip(owner, own, rest):
        rows[i].setdefault("match", []).append(round((o - mu) / sd, 4))         # in spreads of the other captions
    with gzip.open(a.scores, "wt") as f:
        json.dump(d, f)
    print(f"added the caption match to {a.scores}")


def normal(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def fit_two_normals(x: np.ndarray, steps: int = 500):
    """EM for two normal distributions, started at the bottom and the middle of the data.
    Returns ((share, mean, sd) of the lower one, (share, mean, sd) of the upper one)."""
    m, s, w = np.array([np.quantile(x, 0.02), np.median(x)]), np.array([x.std(), x.std()]) / 2, np.array([0.1, 0.9])
    for _ in range(steps):
        d = np.stack([w[k] * normal(x, m[k], s[k]) for k in (0, 1)]) + 1e-300
        r = d / d.sum(0)
        n = r.sum(1)
        w, m = n / len(x), (r * x).sum(1) / n
        s = np.sqrt((r * (x - m[:, None]) ** 2).sum(1) / n).clip(1e-3)
    return tuple((float(w[k]), float(m[k]), float(s[k])) for k in (0, 1))


def probability_seen(x: np.ndarray, fit) -> np.ndarray:
    """Posterior of the lower component; below its mean the answer stays 'seen' (the tails of the fit cross again there)."""
    (w0, m0, s0), (w1, m1, s1) = fit
    a, b = w0 * normal(x, m0, s0) + 1e-300, w1 * normal(x, m1, s1) + 1e-300
    p = a / (a + b)
    p = np.where(x <= m0, np.maximum(p, 1 - 1e-6), p)
    return np.where(x >= m1, np.minimum(p, 1e-6), p)


def decide(a):
    d = json.load(gzip.open(a.scores, "rt"))
    rows = [r for r in d["rows"] if r.get("big")]
    for r in rows:
        r["s"] = float(np.mean(r["big"]) - np.mean(r["small"]))
    rnd = np.array([r["s"] for r in rows if r["group"] == "random"])
    fit = fit_two_normals(rnd)
    share = N_TRAIN_FILES / d["files_total"]
    (w0, m0, s0), (w1, m1, s1) = fit
    print(f"random files: {len(rnd)}")
    print(f"  lower group: {100 * w0:.2f}% of files, gap {m0:+.3f} (sd {s0:.3f})      expected share of training files {100 * share:.2f}%")
    print(f"  upper group: {100 * w1:.2f}% of files, gap {m1:+.3f} (sd {s1:.3f})")
    out = {"fit": fit, "expected_share": share, "groups": {}}
    flagged = []
    for g in ("test", "dev", "random"):
        rs = [r for r in rows if r["group"] == g]
        p = probability_seen(np.array([r["s"] for r in rs]), fit)
        for r, q in zip(rs, p):
            r["p"] = float(q)
        flag = p >= a.min_p
        out["groups"][g] = {"files": len(rs), "flagged": int(flag.sum()), "expected_seen": float(p.sum()),
                            "expected_missed": float(p[~flag].sum()), "unclear_5_to_95": int(((p > 0.05) & (p < 0.95)).sum())}
        print(f"  {g}: {len(rs)} files, {flag.sum()} flagged (p >= {a.min_p}), {p.sum():.1f} expected training files, "
              f"{p[~flag].sum():.2f} expected to be missed, {out['groups'][g]['unclear_5_to_95']} unclear")
        flagged += [r["id"] for r, f in zip(rs, flag) if f]
    missing = [r["id"] for r in d["rows"] if not r.get("big") and r["group"] != "random"]
    print(f"  not scored (does not parse): {len(missing)}")
    if a.out:
        a.out.write_text("".join(f"{n}.mid\n" for n in flagged))
        print(f"wrote {len(flagged)} flagged files to {a.out}")
    return out, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--src", type=Path, required=True)
    s.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    s.add_argument("--random", type=int, default=6000)
    s.add_argument("--dev", type=int, default=320, help="dev candidates to score (256 are needed after dropping)")
    s.add_argument("--windows", type=int, default=6)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    s.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    s.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("match")
    m.add_argument("scores", type=Path)
    m.add_argument("--src", type=Path, required=True)
    m.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    m.add_argument("--windows", type=int, default=6)
    m.add_argument("--batch", type=int, default=32)
    m.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    m.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    d = sub.add_parser("decide")
    d.add_argument("scores", type=Path)
    d.add_argument("--min-p", type=float, default=0.05)
    d.add_argument("--out", type=Path)
    a = p.parse_args()
    {"score": score, "match": match, "decide": decide}[a.cmd](a)


if __name__ == "__main__":
    main()
