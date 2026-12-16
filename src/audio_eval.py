"""Scores on rendered audio: LAION-CLAP similarity with the caption, and Frechet audio distance (FAD).

  python src/audio_eval.py embed runs/eval_base runs/t2m_trained runs/real_test runs/real_reference
  python src/audio_eval.py score runs/eval_base runs/t2m_trained runs/real_test --reference runs/real_reference

embed : render <run>/midi.zip with FluidSynth (48 kHz, gain 1.0 and the soundfont that ships with Text2midi, as in
        its repo), keep the first 40 s (what the Text2midi paper compares against), and save embeddings to
        <run>/audio_emb.npz. Audio itself is not kept.
          CLAP   laion/larger_clap_music_and_speech, the checkpoint Text2midi and InferAlign report. CLAP hears 10 s
                 at a time and by default takes a random 10 s crop; we average over all 10 s windows, which has the
                 same expected value and no randomness.
          VGGish 128-d embeddings before the last ReLU, one per 0.96 s, as in common FAD code (MIDI-LLM uses VGGish).
score : CLAP   mean cosine(caption, audio); a file with no notes counts as 0.
        R@1    how often a piece is closest to its own caption among all captions in the run
        FAD    against the real pieces in --reference (VGGish), and the same distance on CLAP embeddings
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SR, SR_VGG, WINDOW_S, MAX_S = 48000, 16000, 10, 40
FLUIDSYNTH = "ext/audio/bin/fluidsynth"
SOUNDFONT = "ext/text2midi/soundfont.sf2"
CLAP_DIR = "ext/clap_music_speech"
VGGISH = "ext/vggish/vggish.pth"


# --- Rendering ---------------------------------------------------------------------

def render(midi: bytes, max_s: float = MAX_S):
    """Mono float32 audio at 48 kHz, or None if nothing sounds."""
    from scipy.io import wavfile
    if not midi:
        return None
    with tempfile.TemporaryDirectory() as d:
        mid, wav = os.path.join(d, "x.mid"), os.path.join(d, "x.wav")
        Path(mid).write_bytes(midi)
        cmd = [FLUIDSYNTH, "-r", str(SR), "-g", "1.0", "--quiet", "--no-shell", "-T", "wav", "-F", wav, SOUNDFONT, mid]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300, check=True)
            _, x = wavfile.read(wav, mmap=True)
        except Exception:
            return None
        x = np.asarray(x[: int(max_s * SR)], dtype=np.float32) / 32768.0
    if x.ndim == 2:
        x = x.mean(1)
    loud = np.flatnonzero(np.abs(x) > 1e-4)
    if len(loud) == 0:
        return None
    return x[: loud[-1] + 1]                            # cut the silent tail FluidSynth adds


def clap_windows(x: np.ndarray):
    """Consecutive 10 s windows; a last piece shorter than 3 s is dropped unless it is all there is."""
    n = WINDOW_S * SR
    w = [x[i:i + n] for i in range(0, len(x), n)]
    return [v for i, v in enumerate(w) if len(v) == n or i == 0 or len(v) >= 3 * SR]


# --- VGGish (weights: harritaylor/torchvggish) --------------------------------------

def vggish_frames(x16: np.ndarray) -> np.ndarray:
    """Log-mel patches (N, 96, 64) of 16 kHz audio with the original VGGish settings."""
    win, hop, nfft = 400, 160, 512
    if len(x16) < win:
        return np.zeros((0, 96, 64), np.float32)
    n = 1 + (len(x16) - win) // hop
    frames = np.lib.stride_tricks.as_strided(x16, (n, win), (x16.strides[0] * hop, x16.strides[0]))
    hann = 0.5 - 0.5 * np.cos(2 * np.pi / win * np.arange(win))
    spec = np.abs(np.fft.rfft(frames * hann, nfft))
    to_mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)
    bins = to_mel(np.linspace(0.0, SR_VGG / 2, nfft // 2 + 1))
    edges = np.linspace(to_mel(125.0), to_mel(7500.0), 66)
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    fb = np.maximum(0.0, np.minimum((bins[:, None] - lo) / (mid - lo), (hi - bins[:, None]) / (hi - mid)))
    fb[0] = 0.0
    mel = np.log(spec @ fb + 0.01)
    k = len(mel) // 96
    return mel[: k * 96].reshape(k, 96, 64).astype(np.float32)


def load_vggish(path=VGGISH):
    import torch
    import torch.nn as nn

    class VGGish(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 1
            for v in (64, "M", 128, "M", 256, 256, "M", 512, 512, "M"):
                if v == "M":
                    layers.append(nn.MaxPool2d(2, 2))
                else:
                    layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
                    c = v
            self.features = nn.Sequential(*layers)
            self.embeddings = nn.Sequential(nn.Linear(512 * 4 * 6, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU(),
                                            nn.Linear(4096, 128))          # the released net has one more ReLU

        def forward(self, x):                                              # (N, 96, 64)
            h = self.features(x[:, None])
            return self.embeddings(h.permute(0, 2, 3, 1).flatten(1))       # TensorFlow's channel order

    m = VGGish()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


# --- Embedding ------------------------------------------------------------------------

_M = {}


def _init(threads: int):
    import torch
    from transformers import ClapModel, ClapProcessor
    torch.set_num_threads(threads)
    _M["clap"] = ClapModel.from_pretrained(CLAP_DIR).eval()
    _M["proc"] = ClapProcessor.from_pretrained(CLAP_DIR)
    _M["vgg"] = load_vggish()


def embed_one(midi: bytes):
    """(mean-able CLAP window embeddings (w, 512), VGGish embeddings (k, 128), seconds)."""
    import torch
    from scipy.signal import resample_poly
    x = render(midi)
    if x is None:
        return None
    with torch.no_grad():
        f = _M["proc"].feature_extractor(clap_windows(x), sampling_rate=SR, return_tensors="pt")
        c = _M["clap"].get_audio_features(**f)
        c = torch.nn.functional.normalize(c, dim=-1).numpy().astype(np.float32)
        fr = vggish_frames(resample_poly(x, 1, SR // SR_VGG).astype(np.float32))
        v = _M["vgg"](torch.from_numpy(fr)).numpy().astype(np.float32) if len(fr) else np.zeros((0, 128), np.float32)
    return c, v, len(x) / SR


def embed_text(captions):
    import torch
    with torch.no_grad():
        out = []
        for s in range(0, len(captions), 64):
            t = _M["proc"].tokenizer(captions[s:s + 64], return_tensors="pt", padding=True, truncation=True, max_length=512)
            out.append(torch.nn.functional.normalize(_M["clap"].get_text_features(**t), dim=-1).numpy())
    return np.concatenate(out).astype(np.float32)


def embed(runs, procs: int, threads: int, force: bool):
    with ProcessPoolExecutor(procs, initializer=_init, initargs=(threads,)) as pool:
        for run in runs:
            out = run / "audio_emb.npz"
            if out.exists() and not force and out.stat().st_mtime > (run / "midi.zip").stat().st_mtime:
                print(f"{run.name}: up to date", flush=True)
                continue
            t0 = time.time()
            with zipfile.ZipFile(run / "midi.zip") as z:
                idx = json.loads(z.read("index.json"))
                blobs = [z.read(r["name"]) for r in idx]
            res = list(pool.map(embed_one, blobs, chunksize=2))
            caps = list(dict.fromkeys(r["caption"] for r in idx))
            chunks = [caps[i:i + 128] for i in range(0, len(caps), 128)]
            text = np.concatenate(list(pool.map(embed_text, chunks)))
            c = [r[0] if r else np.zeros((0, 512), np.float32) for r in res]
            v = [r[1] if r else np.zeros((0, 128), np.float32) for r in res]
            np.savez(out, prompt=[r["prompt"] for r in idx], sample=[r["sample"] for r in idx],
                     location=[r["location"] for r in idx], caption=[caps.index(r["caption"]) for r in idx], text=text,
                     clap=np.concatenate(c), clap_n=[len(x) for x in c], vgg=np.concatenate(v), vgg_n=[len(x) for x in v],
                     seconds=[r[2] if r else 0.0 for r in res])
            print(f"{run.name}: {len(idx)} files, {sum(r is None for r in res)} silent, median "
                  f"{np.median([r[2] for r in res if r]):.1f} s of audio, took {time.time() - t0:.0f}s", flush=True)


# --- Scoring --------------------------------------------------------------------------

def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two sets of embeddings."""
    from scipy.linalg import sqrtm
    ma, mb, sa, sb = a.mean(0), b.mean(0), np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = sqrtm(sa @ sb)
    if not np.isfinite(root).all():
        e = np.eye(len(sa)) * 1e-6
        root = sqrtm((sa + e) @ (sb + e))
    return float(((ma - mb) ** 2).sum() + np.trace(sa) + np.trace(sb) - 2 * np.trace(np.real(root)))


def load(run: Path) -> dict:
    """All arrays in memory. An open npz file would read a whole array from disk again at every access."""
    with np.load(run / "audio_emb.npz") as z:
        return {k: z[k] for k in z.files}


def clap_per_file(z, keep=None) -> tuple:
    """Per file: mean cosine with its own caption, and whether that caption ranks first among the captions of all
    kept files. The ranking needs the same captions for every system, so dropped ones must not take part."""
    ends = np.cumsum(z["clap_n"])
    pool = np.unique(z["caption"] if keep is None else z["caption"][keep])
    cos, top = np.zeros(len(ends)), np.zeros(len(ends))
    for i, (e, n) in enumerate(zip(ends, z["clap_n"])):
        if n:
            s = (z["clap"][e - n:e] @ z["text"].T).mean(0)
            own = s[z["caption"][i]]
            cos[i], top[i] = own, float(own >= s[pool].max())
    return cos, top


def pick(z, name, keep, first: int = None) -> np.ndarray:
    """Embeddings of the kept files, optionally only the first few windows of each."""
    ends = np.cumsum(z[name + "_n"])
    parts = [z[name][e - n:e][:first] for e, n, k in zip(ends, z[name + "_n"], keep) if k]
    return np.concatenate(parts)


def score(runs, reference: Path, drop: set, samples: int):
    ref = load(reference)
    everything = np.ones(len(ref["prompt"]), bool)
    # FAD over all of the audio (up to 40 s), and over the first 20 s only: systems write pieces of different length, and
    # an opening sounds different from the middle of a piece
    cuts = {"": (None, None), "_20s": (20, 2)}           # VGGish frames of 0.96 s, CLAP windows of 10 s
    refs = {c: (pick(ref, "vgg", everything, nv), pick(ref, "clap", everything, nc)) for c, (nv, nc) in cuts.items()}
    for run in runs:
        z = load(run)
        keep = ~np.isin(z["location"], list(drop))
        cos, top = clap_per_file(z, keep)
        fad = {}
        for s in sorted(set(z["sample"]))[:samples]:     # FAD depends on the set size: one piece per caption each time
            k = keep & (z["sample"] == s)
            for c, (nv, nc) in cuts.items():
                fad.setdefault("fad_vggish" + c, []).append(frechet(pick(z, "vgg", k, nv), refs[c][0]))
                fad.setdefault("fad_clap" + c, []).append(frechet(pick(z, "clap", k, nc), refs[c][1]))
        out = {"run": run.name, "files": int(keep.sum()), "reference_files": len(everything), "clap": float(cos[keep].mean()),
               "clap_R@1": float(top[keep].mean()), "captions": len(np.unique(z["caption"][keep])), **{n: float(np.mean(v)) for n, v in fad.items()},
               "silent": int((z["clap_n"][keep] == 0).sum()),
               "median_seconds": float(np.median(z["seconds"][keep])),
               "rows": [{"prompt": int(p), "sample": int(s), "clap": round(float(c), 4), "top1": int(t)}
                        for p, s, c, t in zip(z["prompt"], z["sample"], cos, top)]}
        (run / "audio.json").write_text(json.dumps(out))
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in out.items() if k != "rows"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("runs", nargs="+", type=Path)
    e.add_argument("--procs", type=int, default=6)
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--force", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("runs", nargs="+", type=Path)
    s.add_argument("--reference", type=Path, required=True)
    s.add_argument("--drop", type=Path, help="file with leaked locations to leave out (splits/test_leaked.txt)")
    s.add_argument("--samples", type=int, default=4, help="average FAD over this many one-per-caption sets")
    a = p.parse_args()
    if a.cmd == "embed":
        embed(a.runs, a.procs, a.threads, a.force)
    else:
        score(a.runs, a.reference, set(a.drop.read_text().split()) if a.drop and a.drop.exists() else set(), a.samples)


if __name__ == "__main__":
    main()
