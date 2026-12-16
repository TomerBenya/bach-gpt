"""Rebuild the list of 10,000 files the base model was trained on, and prove it is right.

The training run drew its files with (slurm/overnight_compound_10k.slurm, commit 52455c3)

    all_files = list(Path("data/midicaps/lmd_full").rglob("*.mid"))
    random.seed(42)
    sample = random.sample(all_files, 10000)

Two things about that draw are not in the repo:
- The folder did not hold all of MidiCaps, only the first 50,000 rows of train.json that are not test rows. Found
  with find_base_files.py: the files the model knows come from the first five folders of train.json and a part of
  the sixth, and never from test rows.
- rglob does not sort, so the draw depends on the order in which the file system lists a folder. On NYU Burst's
  /scratch that order depends only on the file names, so the draw can be repeated there (and only there).

  python src/rebuild_base_list.py draw   --src data/midicaps/lmd_full --out splits/base_files_10k.txt
  python src/rebuild_base_list.py verify --src data/midicaps/lmd_full --list splits/base_files_10k.txt

`verify` rebuilds the training set from the list exactly as compound_dataset.py does (sort,
tokenize, concatenate, cut into 512-step chunks, split with seed 17) and computes the base
model's validation loss on it. The checkpoint stores the value measured in training. All
files are joined into one stream before it is cut, so one wrong file shifts every later
chunk: the two numbers only agree if the whole list is right.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

N_ROWS, N_FILES, DRAW_SEED = 50000, 10000, 42
BLOCK, SPLIT_RATIO, SPLIT_SEED, BATCH = 512, 0.9, 17, 32


def extracted_rows(prompts: str, n_rows: int = N_ROWS) -> set:
    """Locations of the first n_rows rows of train.json that are not official test rows."""
    out = []
    with open(prompts) as f:
        for line in f:
            r = json.loads(line)
            if str(r.get("test_set")).lower() not in ("true", "1"):
                out.append(r["location"])
                if len(out) == n_rows:
                    break
    return set(out)


def draw(src: Path, keep: set, n: int = N_FILES, seed: int = DRAW_SEED) -> tuple[list, int]:
    """The draw of the training job from the files in `keep` (locations such as lmd_full/1/abc.mid)."""
    files = [f for f in src.rglob("*.mid") if f"{src.name}/{f.relative_to(src)}" in keep]
    rng = random.Random(seed)            # same stream as random.seed(seed) + random.sample
    return rng.sample(files, min(n, len(files))), len(files)


def encode_file(path: str):
    """Compound steps of one file as int16, or None if it does not parse."""
    import warnings
    import pretty_midi
    from compound import encode_compound
    warnings.filterwarnings("ignore")
    try:
        return np.asarray(encode_compound(pretty_midi.PrettyMIDI(path)), dtype=np.int16).reshape(-1, 7)
    except Exception:
        return None


def build_stream(seqs: list) -> np.ndarray:
    """Concatenate with one BOS step between pieces (compound_dataset.concat_sequences)."""
    from compound import SENTINELS, STEP_BOS
    sep = np.asarray(SENTINELS, dtype=np.int16).copy()
    sep[0] = STEP_BOS
    parts = []
    for i, s in enumerate(seqs):
        parts.append(s)
        if i < len(seqs) - 1:
            parts.append(sep[None])
    return np.concatenate(parts)


def split_indices(n_chunks: int) -> tuple[list, list]:
    """Chunk indices of the training run's train / validation split (compound_dataset.split_chunks)."""
    idx = list(range(n_chunks))
    random.Random(SPLIT_SEED).shuffle(idx)
    n_train = int(n_chunks * SPLIT_RATIO)
    return idx[:n_train], idx[n_train:]


def index_files(src: Path) -> dict:
    return {p.name: str(p) for p in src.rglob("*.mid")}


def verify(a):
    import torch
    from compound_model import CompoundGPT, CompoundGPTConfig, compound_loss

    by_name = index_files(a.src)
    names = sorted(a.list.read_text().split())          # the sample folder was flat and read sorted
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        seqs = list(pool.map(encode_file, [by_name[n] for n in names], chunksize=8))
    failed = sum(s is None for s in seqs)
    stream = build_stream([s for s in seqs if s is not None])
    n_chunks = len(stream) // BLOCK
    _, val = split_indices(n_chunks)
    print(f"tokenized {len(names) - failed} files ({failed} failed) in {time.time() - t0:.0f}s: "
          f"{len(stream)} steps, {n_chunks} chunks, {len(val)} validation chunks", flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    cfg = CompoundGPTConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["config"].items()})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompoundGPT(cfg).to(dev).eval()
    model.load_state_dict(ck["model_state_dict"])
    losses = []
    with torch.no_grad():
        for s in range(0, len(val), BATCH):
            x = torch.from_numpy(np.stack([stream[i * BLOCK:(i + 1) * BLOCK] for i in val[s:s + BATCH]]).astype(np.int64)).to(dev)
            losses.append(float(compound_loss(model(x[:, :-1]), x[:, 1:])))
            if len(losses) in (10, 50) or len(losses) % 100 == 0:
                print(f"  batch {len(losses)}: running mean {np.mean(losses):.4f}", flush=True)
    out = {"list": str(a.list), "files": len(names), "failed": failed, "chunks": n_chunks, "val_chunks": len(val),
           "val_loss_recomputed": float(np.mean(losses)), "val_loss_in_checkpoint": ck["val_loss"],
           "difference": float(np.mean(losses)) - ck["val_loss"], "device": str(dev)}
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--src", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--prompts", default="data/midicaps_prompts.jsonl", help="rows in the order of train.json")
    v = sub.add_parser("verify")
    v.add_argument("--src", type=Path, required=True)
    v.add_argument("--list", type=Path, required=True)
    v.add_argument("--ckpt", default="hf_ckpt/checkpoints/compound_best.pt")
    v.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    v.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "draw":
        sample, total = draw(a.src, extracted_rows(a.prompts))
        a.out.write_text("".join(f.name + "\n" for f in sample))
        print(f"drew {len(sample)} of {total} files -> {a.out}")
    else:
        verify(a)


if __name__ == "__main__":
    main()
