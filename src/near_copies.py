"""Find near-copies of the same piece in MidiCaps (LMD holds many versions of a song under different names).

  python src/near_copies.py --src data/midicaps/lmd_full --out runs/near_copies.npz

Every piece becomes the set of its 12-note pitch sequences, taken per track. Two pieces are near-copies if these
sets overlap by at least half (Jaccard similarity, estimated from 128 min-hashes; candidates come from 32 bands
of 4). Timing, tempo, velocities, instruments and extra tracks may differ; a transposed version does not count.

Output: ids, cluster (pieces linked directly or through other copies share a label) and copies (number of direct
near-copies), for all files.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N_GRAM, N_HASH, BANDS, MIN_GRAMS = 12, 128, 32, 8
MIN_SIM = 0.5
_rng = np.random.default_rng(7)
_A = _rng.integers(1, 2**63, N_HASH, dtype=np.uint64) | np.uint64(1)
_B = _rng.integers(0, 2**63, N_HASH, dtype=np.uint64)
_P = _rng.integers(1, 2**63, N_GRAM, dtype=np.uint64) | np.uint64(1)


def track_pitches(path: str) -> list:
    """Pitch sequence of every non-drum track, notes ordered by onset and pitch."""
    ext = str(Path(__file__).resolve().parents[1] / "ext" / "site")
    if os.path.isdir(ext) and ext not in sys.path:
        sys.path.append(ext)
    try:
        import symusic                                  # about 50 times faster than pretty_midi
        out = []
        for t in symusic.Score(path).tracks:
            if not t.is_drum and len(t.notes):
                n = t.notes.numpy()
                out.append(n["pitch"][np.lexsort((n["pitch"], n["time"]))])
        return out
    except Exception:
        import pretty_midi
        pm = pretty_midi.PrettyMIDI(path)
        return [np.array([n.pitch for n in sorted(i.notes, key=lambda n: (round(n.start, 3), n.pitch))])
                for i in pm.instruments if not i.is_drum and i.notes]


def grams(tracks: list) -> np.ndarray:
    """Hashes of all 12-note pitch sequences with at least 3 different pitches."""
    out = []
    for p in tracks:
        if len(p) < N_GRAM:
            continue
        w = np.lib.stride_tricks.sliding_window_view(np.asarray(p, dtype=np.uint64), N_GRAM)
        s = np.sort(w, 1)
        w = w[(s[:, 1:] != s[:, :-1]).sum(1) >= 2]
        with np.errstate(over="ignore"):
            out.append(((w + np.uint64(1)) * _P).sum(1, dtype=np.uint64))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.uint64)


def signature(path: str):
    """128 min-hashes of a piece, or None if it has too little melodic material."""
    try:
        g = grams(track_pitches(path))
    except Exception:
        return None
    if len(g) < MIN_GRAMS:
        return None
    sig = np.empty(N_HASH, np.uint32)
    with np.errstate(over="ignore"):
        for k in range(N_HASH):
            h = g * _A[k] + _B[k]
            sig[k] = ((h ^ (h >> np.uint64(29))) >> np.uint64(32)).min()
    return sig


def link(sigs: np.ndarray) -> tuple:
    """(cluster label, number of direct near-copies) per row of min-hashes."""
    n = len(sigs)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    r = N_HASH // BANDS
    for b in range(BANDS):
        key = np.ascontiguousarray(sigs[:, b * r:(b + 1) * r]).view(f"V{4 * r}").ravel()
        order = np.argsort(key, kind="stable")
        new = np.r_[True, key[order][1:] != key[order][:-1]]
        starts = np.flatnonzero(new)
        for s, e in zip(starts, np.r_[starts[1:], n]):
            if e - s > 1:
                g = order[s:e]
                while len(g) > 1:                       # compare with the first; the rest among themselves
                    sim = (sigs[g[1:]] == sigs[g[0]]).mean(1) >= MIN_SIM
                    for j in g[1:][sim]:
                        a, c = find(g[0]), find(j)
                        if a != c:
                            parent[c] = a
                    g = g[1:][~sim]
    label = np.array([find(i) for i in range(n)])
    copies = np.zeros(n, int)
    order = np.argsort(label, kind="stable")
    starts = np.flatnonzero(np.r_[True, label[order][1:] != label[order][:-1]])
    for s, e in zip(starts, np.r_[starts[1:], n]):
        if e - s > 1:
            g = order[s:e]
            for i in g:
                copies[i] = int(((sigs[g] == sigs[i]).mean(1) >= MIN_SIM).sum()) - 1
    return label, copies


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    t0 = time.time()
    files = sorted(a.src.rglob("*.mid"), key=lambda f: f.stem)
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(signature, map(str, files), chunksize=64))
    ok = np.array([i for i, s in enumerate(res) if s is not None])
    print(f"{len(files)} files in {time.time() - t0:.0f}s, {len(files) - len(ok)} without enough melodic material", flush=True)
    label, copies = link(np.stack([res[i] for i in ok]))
    cluster, n = np.full(len(files), -1), np.zeros(len(files), int)
    cluster[ok], n[ok] = ok[label], copies
    np.savez_compressed(a.out, ids=np.array([f.stem for f in files]), cluster=cluster, copies=n)
    size = np.bincount(np.unique(label, return_inverse=True)[1])
    print(f"{100 * (n > 0).mean():.1f}% of files have a near-copy; largest cluster {size.max()}; "
          f"{len(size)} different pieces among {len(ok)} files; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
