"""The scoring code every system goes through."""
import io
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audio_eval as A  # noqa: E402
import export_midi as X  # noqa: E402
import protocol_eval as E  # noqa: E402
import rewards as R  # noqa: E402


def midi_bytes(pitches, bpm=120.0, drums=False):
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(0)
    for i, p in enumerate(pitches):
        inst.notes.append(pretty_midi.Note(80, p, i * 0.25, i * 0.25 + 0.24))
    pm.instruments.append(inst)
    if drums:
        d = pretty_midi.Instrument(0, is_drum=True)
        d.notes += [pretty_midi.Note(90, 42, i * 0.25, i * 0.25 + 0.1) for i in range(40)]
        pm.instruments.append(d)
    b = io.BytesIO()
    pm.write(b)
    return b.getvalue()


def test_tempo_bins_follow_the_published_borders():
    assert [E.tempo_bin(b) for b in (39, 40, 41, 60, 61, 110, 111, 120, 140, 141, 211)] == [0, 0, 1, 1, 2, 4, 5, 5, 5, 6, 8]


def test_relative_keys():
    assert E.relative(0, False) == (9, True)        # C major <-> A minor
    assert E.relative(9, True) == (0, False)
    assert E.relative(6, True) == (9, False)        # F# minor <-> A major


def test_first_tempo_is_read_from_the_file():
    assert E.first_tempo(midi_bytes([60, 62, 64], bpm=97.0)) == pytest.approx(97.0, abs=0.01)


def test_score_file_key_tempo_and_meter(monkeypatch):
    monkeypatch.setattr(E, "music21_key", lambda d: ((9, True), "4/4"))          # pretend music21 said A minor, 4/4
    lab = {"key": "C major", "tempo": 135, "time_signature": "3/4", "instrument_summary": ["Piano"], "instrument_numbers_sorted": [0]}
    r = E.score_file((midi_bytes([57, 60, 64, 69, 72, 76] * 10, bpm=120), lab, 10))
    assert (r["ck"], r["ckd"], r["tb"], r["tbt"], r["ts_ok"]) == (0.0, 1.0, 1.0, 1.0, 0.0)
    r = E.score_file((b"not midi", lab, 10))
    assert r["valid"] == 0 and r["reward"] == 0 and r["tb"] == 0.0


def test_exported_midi_scores_like_the_original_steps():
    """Scoring from the exported file must agree with scoring the compound steps directly."""
    from compound import encode_compound
    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes([57, 60, 64, 69, 72, 76, 59, 62] * 12, drums=True)))
    steps = encode_compound(pm)
    t = R.Target(9, True, frozenset({0, R.DRUMS}))
    direct = R.reward_from_steps(steps, t).as_dict()
    again = R.reward(pretty_midi.PrettyMIDI(io.BytesIO(X.steps_to_bytes(steps))), t).as_dict()
    for k in ("reward", "key", "instruments", "valid", "n_notes", "n_families"):
        assert direct[k] == again[k], k


def test_frechet_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4000, 5))
    assert A.frechet(a, a) == pytest.approx(0.0, abs=1e-6)
    assert A.frechet(a, a + 2.0) == pytest.approx(20.0, abs=1e-6)                # mean shift of 2 in 5 dimensions
    assert A.frechet(a, rng.normal(size=(4000, 5)) * 2) == pytest.approx(5.0, abs=0.5)   # sd 1 vs 2: 5 * (2 - 1)^2


def test_clap_windows_and_vggish_frames():
    sr = A.SR
    assert [len(w) // sr for w in A.clap_windows(np.zeros(25 * sr))] == [10, 10, 5]
    assert [len(w) // sr for w in A.clap_windows(np.zeros(22 * sr))] == [10, 10]      # a 2 s rest is dropped
    assert [len(w) // sr for w in A.clap_windows(np.zeros(2 * sr))] == [2]            # unless it is the whole piece
    f = A.vggish_frames(np.random.default_rng(0).normal(size=A.SR_VGG * 5).astype(np.float32))
    assert f.shape == (5, 96, 64) and np.isfinite(f).all()


def test_clap_score_averages_windows_and_counts_silence_as_zero():
    text = np.eye(3, 512, dtype=np.float32)
    z = {"clap_n": np.array([2, 0, 1]), "caption": np.array([0, 1, 2]), "text": text,
         "clap": np.stack([text[0], text[1], text[2]])}
    cos, top = A.clap_per_file(z)
    assert cos.tolist() == [0.5, 0.0, 1.0] and top[1] == 0 and top[2] == 1
    assert A.pick(dict(z, vgg=None), "clap", [True, False, False]).shape == (2, 512)
    assert A.pick(z, "clap", [True, True, True], 1).tolist() == [text[0].tolist(), text[2].tolist()]     # first window of each


def test_audio_score_from_files(tmp_path, monkeypatch):
    import json
    rng = np.random.default_rng(0)
    n, reads = 40, []

    def save(run, shift):
        run.mkdir()
        k = np.full(2 * n, 3)
        text = rng.normal(size=(n, 512)).astype(np.float32)
        clap = np.repeat(np.tile(text, (2, 1)), 3, 0) + rng.normal(size=(6 * n, 512)).astype(np.float32)
        np.savez(run / "audio_emb.npz", prompt=np.tile(np.arange(n), 2), sample=np.repeat([0, 1], n),
                 location=[f"l{i}" for i in range(n)] * 2, caption=np.tile(np.arange(n), 2), text=text, clap=clap, clap_n=k,
                 vgg=rng.normal(shift, 1, (6 * n, 128)).astype(np.float32), vgg_n=k, seconds=np.full(2 * n, 30.0))

    save(tmp_path / "ref", 0.0); save(tmp_path / "near", 0.1); save(tmp_path / "far", 1.0)
    real = np.lib.npyio.NpzFile.__getitem__
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", lambda self, k: reads.append(k) or real(self, k))
    A.score([tmp_path / "near", tmp_path / "far"], tmp_path / "ref", {"l0"}, 4)
    assert len(reads) == 3 * len(set(reads))                         # every array is read once per file, not once per piece
    near, far = (json.loads((tmp_path / r / "audio.json").read_text()) for r in ("near", "far"))
    assert near["files"] == 2 * (n - 1) and near["captions"] == n - 1 and near["clap_R@1"] == 1.0
    assert near["fad_vggish"] < far["fad_vggish"] and near["fad_vggish_20s"] == near["fad_vggish"]     # 3 windows each


def test_caption_ranking_ignores_the_captions_of_dropped_files():
    text = np.eye(3, 512, dtype=np.float32)
    z = {"clap_n": np.array([1, 1]), "caption": np.array([0, 1]), "text": text,
         "clap": np.stack([0.6 * text[0] + 0.8 * text[1], text[1]])}                  # piece 0 sounds more like caption 1
    assert A.clap_per_file(z)[1].tolist() == [0, 1]
    assert A.clap_per_file(z, np.array([True, False]))[1][0] == 1                     # caption 1 is out, so 0 is its best match


def _score_file(run, locs, matrix, gz_name="scores.json.gz"):
    import rl_common as C
    run.mkdir(parents=True)
    prompts = [C.Prompt(l, R.Target(0, False), l) for l in locs]
    recs = [{"prompt": i, "sample": j, "scores": {"reward": v, "valid": 1.0}} for i, row in enumerate(matrix) for j, v in enumerate(row)]
    C.save_scores(run / gz_name, prompts, recs, {"seed": 0})


def test_compare_drops_leaked_captions_and_pairs_by_caption(tmp_path, capsys, monkeypatch):
    import compare as K
    locs = [f"l{i}" for i in range(20)]
    base = [[0.1 * (i % 5), 0.1 * (i % 5) + 0.2] for i in range(20)]
    better = [[v + 0.3 for v in row] for row in base]
    better[0] = [9.0, 9.0]                                  # a leaked caption that would dominate the mean
    _score_file(tmp_path / "base", locs, base)
    for s in range(2):
        _score_file(tmp_path / f"m_s{s}", locs, [[v + 0.02 * s for v in row] for row in better])
    (tmp_path / "leaked.txt").write_text("l0\n")
    monkeypatch.setattr(sys, "argv", ["x", f"base={tmp_path}/base", f"m={tmp_path}/m_s0,{tmp_path}/m_s1", "--baseline", "base",
                                      "--drop", str(tmp_path / "leaked.txt"), "--out", str(tmp_path / "o.json")])
    K.main()
    import json
    o = json.loads((tmp_path / "o.json").read_text())
    d = o["m"]["difference"]["reward"]
    assert d["captions"] == 19 and d["mean"] == pytest.approx(0.31, abs=1e-6)      # the same +0.31 for every caption ...
    assert d["low"] == pytest.approx(0.31, abs=1e-6)                               # ... so the paired interval has no width
    assert o["m"]["reward"]["sd"] == pytest.approx(0.02 / np.sqrt(2), abs=1e-6) and o["m"]["reward"]["seeds"] == 2
    assert "1 leaked captions dropped" in capsys.readouterr().out


def test_compare_reads_the_other_scores_too(tmp_path, capsys, monkeypatch):
    import gzip
    import json
    import compare as K
    locs = ["l0", "l1", "l2"]
    for name, up in (("a", 0.0), ("b", 0.1)):
        run = tmp_path / name
        _score_file(run, locs, [[0.5], [0.5], [0.5]])
        with gzip.open(run / "protocol.json.gz", "wt") as f:
            json.dump({"rows": [{"prompt": i, "location": l, "ck": 1.0} for i, l in enumerate(locs)]}, f)
        (run / "audio.json").write_text(json.dumps({"fad_vggish": 3.0 - up, "fad_clap": 0.2, "rows": [
            {"prompt": i, "clap": 0.2 + up * i, "top1": i % 2} for i in range(3)]}))
        (run / "independent.json").write_text(json.dumps({"rows": [
            {"location": l, "own_clap": 0.3, "own_top1": 1.0, "key_kk": float(up > 0)} for l in locs]}))
    (tmp_path / "drop.txt").write_text("l0\n")
    monkeypatch.setattr(sys, "argv", ["x", f"a={tmp_path}/a", f"b={tmp_path}/b", "--baseline", "a", "--drop", str(tmp_path / "drop.txt"),
                                      "--out", str(tmp_path / "o.json")])
    K.main()
    o = json.loads((tmp_path / "o.json").read_text())
    assert o["a"]["clap_top1"]["mean"] == 0.5 and o["a"]["clap_top1"]["captions"] == 2        # l0 is dropped
    assert o["b"]["difference"]["clap"]["mean"] == pytest.approx(0.15)
    assert o["b"]["difference"]["key_kk"]["mean"] == 1.0
    assert o["b"]["difference"]["fad_vggish"]["mean"] == pytest.approx(-0.1)
    assert "-0.100 |" in capsys.readouterr().out                                              # no interval for a whole-run score


def test_export_handles_both_record_kinds_and_writes_missing_scores(tmp_path):
    """Compound steps (our models) and MIDI bytes (Text2midi) end up in the same kind of zip."""
    import gzip
    import json
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from compound import encode_compound
    song = midi_bytes([57, 60, 64, 69, 72, 76, 59, 62] * 4)
    steps = encode_compound(pretty_midi.PrettyMIDI(io.BytesIO(song)))
    t = R.Target(9, True, frozenset({0}))
    sc = {"reward": 0.5, "valid": 1.0}
    recs = [{"prompt": 0, "sample": 0, "steps": steps, "scores": sc}, {"prompt": 1, "sample": 0, "midi": song, "scores": sc},
            {"prompt": 1, "sample": 7, "midi": song, "scores": sc}]
    torch.save({"prompts": [("a", t, "x/a.mid"), ("b", t, "x/b.mid")], "records": recs}, tmp_path / "samples.pt")
    with ThreadPoolExecutor(2) as pool:
        X.export_run(tmp_path, 4, pool)
    with zipfile.ZipFile(tmp_path / "midi.zip") as z:
        idx = json.loads(z.read("index.json"))
        assert [(r["prompt"], r["sample"], r["location"]) for r in idx] == [(0, 0, "x/a.mid"), (1, 0, "x/b.mid")]
        assert z.read(idx[1]["name"]) == song
        n = [sum(len(i.notes) for i in pretty_midi.PrettyMIDI(io.BytesIO(z.read(r["name"]))).instruments) for r in idx]
        assert n[0] == n[1] == 32
    d = json.load(gzip.open(tmp_path / "scores.json.gz", "rt"))
    assert d["location"] == ["x/a.mid", "x/b.mid"] and d["cols"]["reward"] == [[0.5], [0.5, 0.5]]



def test_roundtrip_keeps_the_notes_and_respects_the_cut():
    blob = midi_bytes([60, 64, 67, 72] * 16, bpm=90.0)
    count = lambda b: sum(len(i.notes) for i in pretty_midi.PrettyMIDI(io.BytesIO(b)).instruments)
    full, cut = X.roundtrip((blob, 0)), X.roundtrip((blob, 20))
    assert count(full) == 64 and 0 < count(cut) <= 20
    got = sorted({n.pitch for i in pretty_midi.PrettyMIDI(io.BytesIO(full)).instruments for n in i.notes})
    assert got == [60, 64, 67, 72]
    assert E.first_tempo(full) == pytest.approx(120.0)               # the tokenizer drops the tempo
