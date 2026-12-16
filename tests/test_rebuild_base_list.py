"""The rebuilt training set must match compound_dataset.py step for step."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compound_dataset as CD  # noqa: E402
import rebuild_base_list as B  # noqa: E402


def _write(path, seed, n=60):
    rng = random.Random(seed)
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=rng.choice([0, 24, 40]))
    for i in range(n):
        p = rng.randint(40, 80)
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=p, start=i * 0.25, end=i * 0.25 + 0.2))
    pm.instruments.append(inst)
    pm.write(str(path))


def test_draw_matches_the_training_job(tmp_path):
    """The job ran on a folder that only held the first rows of train.json without the test rows."""
    full, part = tmp_path / "a" / "lmd_full", tmp_path / "b" / "lmd_full"
    rows = [{"location": f"lmd_full/{'ab'[i % 2]}/{i:03d}.mid", "test_set": i % 10 == 0} for i in range(80)]
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    kept = [r["location"] for r in rows if not r["test_set"]][:50]
    for r in rows:
        for root in [full] + ([part] if r["location"] in kept else []):
            f = root.parent / r["location"]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
    keep = B.extracted_rows(str(tmp_path / "p.jsonl"), 50)
    assert keep == set(kept)
    random.seed(42)
    want = random.sample([f.name for f in full.rglob("*.mid") if f.name in {f.name for f in part.rglob("*.mid")}], 20)
    got, total = B.draw(full, keep, n=20)
    assert [f.name for f in got] == want and total == 50


def test_chunks_and_split_match_compound_dataset(tmp_path):
    for i in range(6):
        _write(tmp_path / f"{i}.mid", i)
    (tmp_path / "broken.mid").write_bytes(b"not a midi file")
    seqs, failed = CD.load_encoded_compound_sequences(tmp_path)
    assert failed == 1
    stream = CD.concat_sequences(seqs)
    chunks = CD.chunk_compound_stream(stream, 32)
    _, val = CD.split_chunks(chunks, B.SPLIT_RATIO, B.SPLIT_SEED)

    paths = sorted(tmp_path.glob("*.mid"))
    mine = B.build_stream([s for s in (B.encode_file(str(p)) for p in paths) if s is not None])
    assert np.array_equal(mine, np.asarray(stream))
    _, vi = B.split_indices(len(mine) // 32)
    assert len(vi) == len(val) > 0
    for i, v in zip(vi, val):
        assert np.array_equal(mine[i * 32:(i + 1) * 32], v.numpy())
