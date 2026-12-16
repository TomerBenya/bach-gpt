"""Write the MIDI files of one or more systems as <run>/midi.zip, so every system is scored from its files.

  python src/export_midi.py runs/eval_base runs/t2m_trained --per-prompt 4
  python src/export_midi.py --ground-truth data/midicaps --split test --out runs/real_test
  python src/export_midi.py --ground-truth data/midicaps --split reference --n 2000 --out runs/real_reference
  python src/export_midi.py --ground-truth data/midicaps --split test --roundtrip --max-steps 384 --out runs/real_roundtrip384

Inside the zip: index.json (one row per file: name, prompt, sample, location, caption) and the .mid files.
Runs come from rl_generate.py (compound steps) or text2midi.py (MIDI bytes). `reference` draws real pieces
from MidiCaps' official test rows that are not in our test split: the reference set for FAD. --roundtrip sends
the real pieces through our tokenizer and back: the best our model could ever sound with this tokenizer.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def steps_to_bytes(steps) -> bytes:
    import rewards as R
    buf = io.BytesIO()
    R.steps_to_midi(steps).write(buf)
    return buf.getvalue()


def write_zip(path: Path, rows, blobs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("index.json", json.dumps(rows))
        for r, b in zip(rows, blobs):
            z.writestr(r["name"], b)
    print(f"{path}: {len(rows)} files, {sum(len(b) == 0 for b in blobs)} empty", flush=True)


def export_run(run: Path, per_prompt: int, pool):
    import torch
    import rl_common as C
    data = torch.load(run / "samples.pt", weights_only=False)
    if not (run / "scores.json.gz").exists():           # runs sampled before rl_generate.py wrote this file
        C.save_scores(run / "scores.json.gz", [C.Prompt(c, t, l) for c, t, l in data["prompts"]], data["records"],
                      {"from": "samples.pt"})
    recs = [r for r in data["records"] if not per_prompt or r["sample"] < per_prompt]
    rows = [{"name": f"p{r['prompt']:04d}_s{r['sample']:02d}.mid", "prompt": r["prompt"], "sample": r["sample"],
             "location": data["prompts"][r["prompt"]][2], "caption": data["prompts"][r["prompt"]][0]} for r in recs]
    todo = [r["steps"] for r in recs if "steps" in r]
    made = iter(pool.map(steps_to_bytes, todo, chunksize=32))
    write_zip(run / "midi.zip", rows, [next(made) if "steps" in r else r["midi"] for r in recs])


def roundtrip(job) -> bytes:
    """A MIDI file after encoding it with our tokenizer, cutting it to max_steps (0 = not at all) and decoding it."""
    import pretty_midi
    from compound import STEP_BOS, encode_compound
    blob, max_steps = job
    steps = [s for s in encode_compound(pretty_midi.PrettyMIDI(io.BytesIO(blob))) if s[0] != STEP_BOS]
    return steps_to_bytes(steps[:max_steps] if max_steps else steps)


def export_real(root: Path, prompts, out: Path, pool=None, max_steps: int = 0):
    """Real pieces as they are, or through the tokenizer and back if a process pool is given."""
    rows, blobs = [], []
    for i, p in enumerate(prompts):
        f = root / p.location
        if f.exists():
            rows.append({"name": f"p{i:04d}_s00.mid", "prompt": i, "sample": 0, "location": p.location, "caption": p.caption})
            blobs.append(f.read_bytes())
    if pool:
        blobs = list(pool.map(roundtrip, [(b, max_steps) for b in blobs], chunksize=8))
    write_zip(out / "midi.zip", rows, blobs)


def main():
    import rl_common as C
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--per-prompt", type=int, default=4, help="0 = all samples")
    p.add_argument("--ground-truth", type=Path, help="folder that holds lmd_full/")
    p.add_argument("--split", choices=["dev", "test", "reference"], default="test")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--roundtrip", action="store_true", help="real pieces through our tokenizer and back")
    p.add_argument("--max-steps", type=int, default=0, help="with --roundtrip: cut to this many steps (generation uses 384)")
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    pool = ProcessPoolExecutor(a.workers)
    if a.ground_truth:
        if a.split == "reference":
            held = {q.location for s in ("test", "dev") for q in C.load_prompts(a.prompts, s)}
            rows = [q for q in C.usable_prompts(a.prompts)[1] if q.location not in held]
            rows = random.Random(23).sample(rows, min(a.n, len(rows)))
        else:
            rows = C.load_prompts(a.prompts, a.split)
        export_real(a.ground_truth, rows, a.out, pool if a.roundtrip else None, a.max_steps)
    for run in a.runs:
        export_run(run, a.per_prompt, pool)
    pool.shutdown()


if __name__ == "__main__":
    main()
