"""Tests for src/transpose.py: moving a piece into the caption's key changes the key and nothing else."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC), str(Path(__file__).resolve().parent)]
import rewards as R  # noqa: E402
import transpose as T  # noqa: E402
from compound import STEP_NOTE, encode_compound  # noqa: E402
from test_rewards import piece  # noqa: E402
from tokenizer import DRUM_VOICE  # noqa: E402


def notes(steps, drums):
    return [s for s in steps if s[0] == STEP_NOTE and (s[5] == DRUM_VOICE) == drums]


@pytest.mark.parametrize("minor", [False, True])
def test_every_key_can_be_reached_and_only_the_pitches_change(minor):
    steps = encode_compound(piece(2, minor, programs=(0, 40), drums=True))
    before = R.analyze(R.steps_to_midi(steps))
    assert (before.tonic, before.minor) == (2, minor)
    for tonic in range(12):
        moved = T.into_key(steps, R.Target(tonic, minor, before.families))
        after = R.analyze(R.steps_to_midi(moved))
        assert (after.tonic, after.minor) == (tonic, minor)
        assert after.families == before.families and after.n_notes == before.n_notes
        assert after.duration_s == before.duration_s and after.pc_entropy == pytest.approx(before.pc_entropy)
        assert notes(moved, True) == notes(steps, True) and len(notes(steps, True)) > 0
        shifts = {m[1] - s[1] for m, s in zip(notes(moved, False), notes(steps, False))}
        assert len(shifts) == 1 and abs(shifts.pop()) <= 6
        assert [s[:1] + s[2:] for s in moved] == [list(s[:1]) + list(s[2:]) for s in steps]


def test_a_piece_in_the_wrong_mode_is_not_used():
    steps = encode_compound(piece(0, False))
    assert T.into_key(steps, R.Target(0, True, frozenset({0}))) is None


def test_notes_never_leave_the_range():
    steps = encode_compound(piece(0, False))
    top = T.N_PITCH - 1 - max(s[1] for s in notes(steps, False))
    assert T.transpose(steps, top) is not None and T.transpose(steps, top + 1) is None
    high = T.transpose(steps, top)                                    # no room upwards: has to go down instead
    tonic = R.analyze(R.steps_to_midi(high)).tonic
    moved = T.into_key(high, R.Target((tonic + 1) % 12, False, frozenset({0})))
    assert notes(moved, False)[0][1] - notes(high, False)[0][1] == -11


def test_samples_from_before_the_sampler_fix_are_refused():
    steps = encode_compound(piece(0, False))
    i = next(i for i, s in enumerate(steps) if s[0] == STEP_NOTE)
    steps[i] = [STEP_NOTE, T.SENTINELS[1]] + list(steps[i][2:])
    with pytest.raises(ValueError, match="without a pitch"):
        T.transpose(steps, 1)


def test_output_feeds_cloning_and_dpo(tmp_path):
    from rl_bc import select_best
    from rl_dpo import build_pairs
    both = frozenset({0, 5})                                          # piano and strings
    targets = [R.Target(8, True, both), R.Target(6, False, both)]     # Ab minor, F# major
    prompts = [(f"caption {i}", t, f"loc{i}") for i, t in enumerate(targets)]
    recs = []
    for i, t in enumerate(targets):
        for j, (tonic, minor) in enumerate([(0, True), (0, False), (7, True)]):
            st = encode_compound(piece(tonic, minor, programs=(0, 40)))
            recs.append({"prompt": i, "sample": j, "steps": st, "scores": dict(R.reward_from_steps(st, t).as_dict(), length=len(st))})
    torch.save({"args": {}, "prompts": prompts, "records": recs}, tmp_path / "samples.pt")
    for flags, n in (([], 3), (["--keep-original"], 9)):
        out = tmp_path / f"out{n}"
        subprocess.run([sys.executable, str(SRC / "transpose.py"), "--data", str(tmp_path / "samples.pt"), "--out", str(out),
                        "--workers", "2", *flags], check=True, capture_output=True)
        d = torch.load(out / "samples.pt", weights_only=False)
        assert len(d["records"]) == n                                 # 2 of 3 fit the minor caption, 1 of 3 the major one
        best = select_best(d, top=1, min_reward=0.9)
        assert [b[0] for b in best] == ["caption 0", "caption 1"] and all(b[2] == 1.0 for b in best)
    assert len(build_pairs(d, 0.25)) == 2                             # right key against an untouched sample in a wrong one
    s = json.loads((out / "summary.json").read_text())
    assert s["exact key after moving"] == 1.0 and s["transposed"]["minor"]["best of N"] == 1.0 > s["as sampled"]["minor"]["best of N"]
