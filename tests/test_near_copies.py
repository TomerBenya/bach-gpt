"""Near-copy detection on small hand-made pieces."""
import random
import sys
from pathlib import Path

import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import near_copies as N  # noqa: E402


def piece(path, pitches, tempo=120.0, program=0, extra=None, shift=0, drop=0.0, seed=0):
    rng = random.Random(seed)
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for k, ps in enumerate([pitches] + ([extra] if extra else [])):
        i = pretty_midi.Instrument(program + k)
        i.notes = [pretty_midi.Note(rng.randint(40, 100), p + shift, j * 30 / tempo, j * 30 / tempo + 0.1)
                   for j, p in enumerate(ps) if rng.random() >= drop]
        pm.instruments.append(i)
    pm.write(str(path))
    return str(path)


def test_versions_of_a_song_are_linked_and_other_songs_are_not(tmp_path):
    rng = random.Random(1)
    a, b, c = ([rng.randint(48, 84) for _ in range(400)] for _ in range(3))
    files = [piece(tmp_path / "0.mid", a), piece(tmp_path / "1.mid", a, tempo=97, program=24, seed=3),      # other tempo and instrument
             piece(tmp_path / "2.mid", a, extra=c[:100], seed=4), piece(tmp_path / "3.mid", b),             # an added short track; another song
             piece(tmp_path / "4.mid", a, shift=3), piece(tmp_path / "5.mid", b[:380], seed=5)]             # transposed; cut short
    sig = np.stack([N.signature(f) for f in files])
    label, copies = N.link(sig)
    assert label[0] == label[1] == label[2] and label[3] == label[5]
    assert len({label[0], label[3], label[4]}) == 3
    assert copies.tolist() == [2, 2, 2, 1, 0, 1]


def test_similarity_estimate_is_close_to_the_true_overlap(tmp_path):
    rng = random.Random(2)
    a = [rng.randint(40, 90) for _ in range(1500)]
    f1, f2 = piece(tmp_path / "a.mid", a), piece(tmp_path / "b.mid", a[500:] + [rng.randint(40, 90) for _ in range(500)])
    g1, g2 = (set(N.grams(N.track_pitches(f)).tolist()) for f in (f1, f2))
    true = len(g1 & g2) / len(g1 | g2)
    est = (N.signature(f1) == N.signature(f2)).mean()
    assert 0.4 < true < 0.6 and abs(est - true) < 0.13


def test_pieces_without_melody_get_no_fingerprint(tmp_path):
    pm = pretty_midi.PrettyMIDI()
    d = pretty_midi.Instrument(0, is_drum=True)
    d.notes = [pretty_midi.Note(90, 42, i * .1, i * .1 + .05) for i in range(200)]
    pm.instruments.append(d)
    pm.write(str(tmp_path / "d.mid"))
    assert N.signature(str(tmp_path / "d.mid")) is None
    assert N.signature(piece(tmp_path / "r.mid", [60] * 300)) is None          # one repeated note
