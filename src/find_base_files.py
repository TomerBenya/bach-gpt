"""Which MidiCaps files did the base model train on? Decide it per file from the model itself.

The list of its 10,000 training files is lost: repeating the draw (rebuild_base_list.py) gives files the
model has clearly not seen (loss 3.30 per step against 2.49 stored in the checkpoint for held-back chunks
of its training songs). Two models were trained on that same folder:

    hf_ckpt/checkpoints/compound_best.pt   57M, 20 epochs, train loss 2.15 / validation 2.49   (the base model)
    compound_best.pt                       19M, 10 epochs, train loss 2.97 / validation 2.88

Both find the same music hard, but the larger one has memorised much more of the folder. So the gap
loss(57M) - loss(19M), compared with other music of the same difficulty, is much lower for training files.
Second signal: the caption matching model was trained on the same files with their captions, so it matches
those pairs better than it should.

  python src/find_base_files.py score  --src data/midicaps/lmd_full --out runs/membership.json.gz
  python src/find_base_files.py match  runs/membership.json.gz --src data/midicaps/lmd_full
  python src/find_base_files.py decide runs/membership.json.gz --copies runs/near_copies.npz --out data/base_files_flagged.txt

score  : both losses for every test caption's file, the first dev candidates, and --random files from all of MidiCaps.
decide : fit two groups to the random files, without telling the fit how many to expect. LMD holds many near-copies
         of the same song, and a near-copy of a training file counts as seen too. Check: a file with k near-copies
         (near_copies.py) was seen with probability 1 - (1 - 5.94%)^(k + 1), which predicts the share of seen files.
         Test and dev files that were seen with probability --min-p or more go to --out (for make_splits.py).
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


def unseen_curve(gap, hard, n_bins: int = 25):
    """Typical gap of unseen music and its spread, as a function of how hard the music is (loss of the small model).
    Training files only ever lie below, so both are read from the upper part of the data."""
    o = np.argsort(hard)
    w = max(min(200, len(o)), len(o) // n_bins)
    xs, mid, sd = [], [], []
    for a in range(0, len(o) - w + 1, max(1, w // 2)):
        g = gap[o[a:a + w]]
        m = np.median(g)
        for _ in range(8):                                   # move to the middle of the upper group
            s = max(0.05, np.percentile(g[g >= m], 68) - m)
            m = np.median(g[g > m - s])
        xs.append(np.median(hard[o[a:a + w]]))
        mid.append(m)
        sd.append(max(0.05, np.percentile(g[g >= m] - m, 68.3)))
    return np.array(xs), np.array(mid), np.array(sd)


def standardized_gap(rows) -> np.ndarray:
    """Per file: the gap between the two models in spreads of unseen music of the same difficulty, averaged over
    its windows. Openings are treated separately; the models find them different from the rest."""
    own = np.concatenate([[i] * len(r["big"]) for i, r in enumerate(rows)])
    first = np.concatenate([[k == 0 for k in range(len(r["big"]))] for r in rows])
    hard = np.concatenate([r["small"] for r in rows])
    gap = np.concatenate([r["big"] for r in rows]) - hard
    rnd = np.array([r["group"] == "random" for r in rows])[own]
    z = np.zeros(len(gap))
    for k in (first, ~first):
        if k.any():
            xs, mid, sd = unseen_curve(gap[k & rnd], hard[k & rnd])
            z[k] = (gap[k] - np.interp(hard[k], xs, mid)) / np.interp(hard[k], xs, sd)
    return np.bincount(own, z) / np.bincount(own)


def gauss(x, m, s):
    """Product of normal densities over the columns of x."""
    return np.exp(-0.5 * (((x - m) / s) ** 2).sum(1)) / (np.prod(s) * (2 * np.pi) ** (x.shape[1] / 2))


def fit_two_groups(x: np.ndarray, steps: int = 500) -> dict:
    """EM for 'seen' and 'unseen', each a normal distribution with its own mean and spread per signal. Every column
    must be lower for seen files. Started from the files in the lowest 5%."""
    low = x[:, 0] <= np.quantile(x[:, 0], 0.05)
    r = np.where(low, 0.95, 0.05)
    for _ in range(steps):
        g = {}
        for name, w in (("seen", r), ("unseen", 1 - r)):
            m = (w[:, None] * x).sum(0) / w.sum()
            g[name] = (w.mean(), m, np.sqrt((w[:, None] * (x - m) ** 2).sum(0) / w.sum()).clip(1e-3))
        a, b = (g[k][0] * gauss(x, *g[k][1:]) + 1e-300 for k in ("seen", "unseen"))
        r = a / (a + b)
    return g


def probability_seen(x: np.ndarray, g: dict) -> np.ndarray:
    """Posterior of 'seen'. Signals beyond a group's centre are pulled back to it, so that more extreme values
    never make the answer less certain."""
    x = np.clip(x, g["seen"][1], g["unseen"][1])
    a, b = (g[k][0] * gauss(x, *g[k][1:]) + 1e-300 for k in ("seen", "unseen"))
    return a / (a + b)


def decide(a):
    d = json.load(gzip.open(a.scores, "rt"))
    rows = [r for r in d["rows"] if r.get("big")]
    group = np.array([r["group"] for r in rows])
    signals = [standardized_gap(rows)]
    if all(r.get("match") for r in rows):
        signals.append(-np.array([np.mean(r["match"]) for r in rows]))        # lower = better match = seen
    x, p = np.stack(signals, 1), np.zeros(len(rows))
    length = np.array([min(len(r["big"]), 3) for r in rows])                  # short pieces are noisier: fit them apart
    for k in (1, 2, 3):
        fit_on = (length == k) & (group == "random")
        g = fit_two_groups(x[fit_on])
        p[length == k] = probability_seen(x[length == k], g)
        print(f"pieces with {k}{'+' if k == 3 else ''} windows, {fit_on.sum()} random files: " + "; ".join(
            f"{n} {100 * w:.1f}% at {np.round(m, 2)} spread {np.round(s, 2)}" for n, (w, m, s) in g.items()))
    out = {"groups": {}}
    copies = None
    if a.copies:
        c = np.load(a.copies)
        by = dict(zip(c["ids"], c["copies"]))
        copies = np.array([by[r["id"]] for r in rows])
    share = N_TRAIN_FILES / d["files_total"]
    print(f"share of MidiCaps the base model was trained on: {100 * share:.2f}%")
    for name in ("random", "test", "dev"):
        k = group == name
        flag = p[k] >= a.min_p
        o = {"files": int(k.sum()), "seen_share": float(p[k].mean()), "flagged": int(flag.sum()),
             "expected_missed": float(p[k][~flag].sum()), "unclear": int(((p[k] > 0.05) & (p[k] < 0.95)).sum())}
        if copies is not None:
            o["share_predicted_from_copies"] = float((1 - (1 - share) ** (copies[k] + 1)).mean())
            o["seen_share_by_copies"] = {lab: [int((k & q).sum()), float(p[k & q].mean())] for lab, q in
                                         (("0", copies == 0), ("1-2", (copies > 0) & (copies < 3)), ("3-9", (copies > 2) & (copies < 10)),
                                          ("10+", copies > 9)) if (k & q).any()}
        out["groups"][name] = o
        print(f"  {name}: " + json.dumps(o))
    if a.out:
        flagged = [r["id"] for r, q, n in zip(rows, p, group) if q >= a.min_p and n != "random"]
        a.out.write_text("".join(f"{n}.mid\n" for n in flagged))
        print(f"wrote {len(flagged)} flagged test and dev files to {a.out}")
    for r, q in zip(rows, p):
        r["p"] = float(q)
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
    d.add_argument("--copies", type=Path, help="runs/near_copies.npz: check the result against the number of near-copies")
    d.add_argument("--out", type=Path)
    a = p.parse_args()
    {"score": score, "match": match, "decide": decide}[a.cmd](a)


if __name__ == "__main__":
    main()
