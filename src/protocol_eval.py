"""Key, tempo, meter and instrument scores computed from MIDI files, the way the text-to-MIDI papers do it.

  ext/mir/bin/python src/protocol_eval.py runs/eval_base runs/t2m_trained runs/real_test

Reads <run>/midi.zip (src/export_midi.py), writes <run>/protocol.json.gz (one row per file) and a summary.
No torch needed. MidiCaps was labelled with music21 9.1.0 (Python >= 3.10), and the key is read the same way
here: midiFileToStream + analyze('keys'). Older versions crash on drum parts, so the version is checked.

  CK   key of the piece = key in the MidiCaps label          CKD  ... or its relative major/minor
  TB   tempo in the same bin as the label                    TBT  ... or a neighbouring bin
       (borders 40/60/70/90/110/140/160/210 BPM; tempo = first set_tempo message, as in MidiCaps)
  TS   first time signature = label
  The verifier's own numbers (exact key, instrument F1, validity, reward) are computed from the same file.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import signal
import sys
import tempfile
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
TEMPO_BORDERS = (40, 60, 70, 90, 110, 140, 160, 210)
M21_VERSION = "9.1.0"


def tempo_bin(bpm: float) -> int:
    return int(np.sum(bpm > np.array(TEMPO_BORDERS)))


def relative(tonic: int, minor: bool) -> tuple:
    """Relative major of a minor key and the other way round."""
    return ((tonic + 3) % 12, False) if minor else ((tonic - 3) % 12, True)


def music21_key(data: bytes):
    """(tonic pitch class, is_minor, first time signature) with MidiCaps' own calls; None where music21 fails."""
    from music21 import midi
    mf = midi.MidiFile()
    mf.openFileLike(io.BytesIO(data))
    mf.read()
    s = midi.translate.midiFileToStream(mf)
    try:
        k = s.analyze("keys")
        key = (int(k.tonic.pitchClass), k.mode == "minor")
    except Exception:
        key = None
    try:
        ts = s.getTimeSignatures()[0]
        meter = f"{ts.numerator}/{ts.denominator}"
    except Exception:
        meter = None
    return key, meter


def first_tempo(data: bytes):
    import mido
    with tempfile.NamedTemporaryFile(suffix=".mid") as f:
        f.write(data)
        f.flush()
        for msg in mido.MidiFile(f.name):
            if msg.type == "set_tempo":
                return float(mido.tempo2bpm(msg.tempo))
    return None


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def score_file(args):
    """One row of scores for a MIDI file given its MidiCaps label row."""
    import pretty_midi
    import rewards as R
    warnings.filterwarnings("ignore")
    data, label, limit = args
    t = R.target_from_row(label)
    row = {"key": None, "bpm": None, "ts": None}
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(limit)
    try:
        row["key"], row["ts"] = music21_key(data)
    except _Timeout:
        row["timeout"] = 1
    except Exception:
        pass
    finally:
        signal.alarm(0)
    try:
        row["bpm"] = first_tempo(data)
    except Exception:
        pass
    try:
        pm = pretty_midi.PrettyMIDI(io.BytesIO(data))
    except Exception:
        pm = pretty_midi.PrettyMIDI()
    s = R.reward(pm, t).as_dict()
    key = tuple(row["key"]) if row["key"] else None
    want = (t.tonic, t.minor)
    row["ck"] = float(key == want)
    row["ckd"] = float(key is not None and (key == want or key == relative(*want)))
    bpm, lab = row["bpm"], label.get("tempo")
    if lab:
        d = None if not bpm else abs(tempo_bin(round(bpm)) - tempo_bin(lab))
        row["tb"], row["tbt"] = float(d == 0), float(d is not None and d <= 1)
    if label.get("time_signature"):
        row["ts_ok"] = float(row["ts"] == label["time_signature"])
    row.update({k: round(float(s[k]), 4) for k in ("reward", "key_exact", "instruments", "valid", "pc_entropy", "n_notes",
                                                   "duration_s", "n_families")})
    return row


def summarize(rows):
    keys = ("ck", "ckd", "tb", "tbt", "ts_ok", "reward", "key_exact", "instruments", "valid", "pc_entropy", "n_notes", "duration_s")
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys if any(k in r for r in rows)}


def load_labels(prompts: str, locations: set) -> dict:
    out = {}
    with open(prompts) as f:
        for line in f:
            r = json.loads(line)
            if r["location"] in locations:
                out[r["location"]] = r
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--limit", type=int, default=120, help="seconds allowed for music21 per file")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    import music21
    if music21.__version__ != M21_VERSION:
        raise SystemExit(f"music21 {music21.__version__}: MidiCaps used {M21_VERSION}; run this with ext/mir/bin/python")
    with ProcessPoolExecutor(a.workers) as pool:
        for run in a.runs:
            out = run / "protocol.json.gz"
            if out.exists() and not a.force and out.stat().st_mtime > (run / "midi.zip").stat().st_mtime:
                print(f"{run.name}: up to date")
                continue
            with zipfile.ZipFile(run / "midi.zip") as z:
                idx = json.loads(z.read("index.json"))
                blobs = [z.read(r["name"]) for r in idx]
            lab = load_labels(a.prompts, {r["location"] for r in idx})
            if lab and "tempo" not in next(iter(lab.values())):
                raise SystemExit(f"{a.prompts} has no tempo column: rebuild it with src/prep_prompts.py")
            rows = list(pool.map(score_file, [(b, lab[r["location"]], a.limit) for b, r in zip(blobs, idx)], chunksize=4))
            for r, i in zip(rows, idx):
                r.update(prompt=i["prompt"], sample=i["sample"], location=i["location"])
            s = summarize(rows)
            with gzip.open(out, "wt") as f:
                json.dump({"run": run.name, "music21": music21.__version__, "n": len(rows), "summary": s, "rows": rows}, f)
            print(f"{run.name:28s} n={len(rows)} " + " ".join(f"{k}={v:.3f}" for k, v in s.items())
                  + f" music21_timeouts={sum(r.get('timeout', 0) for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
