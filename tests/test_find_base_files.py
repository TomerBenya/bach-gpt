"""The per-file test for training files of the base model."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import find_base_files as F  # noqa: E402
from test_rebuild_base_list import _write  # noqa: E402


def test_windows_stay_inside_the_piece_and_do_not_overlap():
    assert F.pick_windows(100, 6) == [0]
    assert F.pick_windows(512 * 3 + 5, 6) == [0, 512, 1024]
    w = F.pick_windows(512 * 40, 6)
    assert len(w) == 6 and w[0] == 0 and w[-1] == 512 * 39 and all(b - a >= 512 for a, b in zip(w, w[1:]))


def test_window_losses_match_the_training_loss_and_ignore_padding(tmp_path):
    from compound_model import CompoundGPT, CompoundGPTConfig, compound_loss
    _write(tmp_path / "a.mid", 0, n=40)                      # far shorter than a window
    w = F.windows_of_file((str(tmp_path / "a.mid"), 6))
    assert w.shape == (1, 512, 7)
    torch.manual_seed(0)
    m = CompoundGPT(CompoundGPTConfig(block_size=512, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0)).eval()
    x = torch.from_numpy(np.concatenate([w, w]).astype(np.int64))
    n = int((x[0, :, 0] != F.np.int64(x[0, -1, 0])).sum())   # real steps: everything before the padding
    with torch.no_grad():
        want = float(compound_loss(m(x[:1, :n - 1]), x[:1, 1:n]))
    got = F.window_losses(m, x)
    assert got[0] == pytest.approx(want, abs=1e-4) and got[1] == pytest.approx(got[0], abs=1e-5)


def _fake_scores(path, rng, n=5000, share=0.06, match=True):
    def row(group, i, seen):
        k = int(rng.choice([1, 2, 6], p=[0.15, 0.05, 0.8]))
        hard = rng.uniform(1, 5)                                     # the normal gap depends on how hard the piece is ...
        usual, spread = 0.3 - 0.06 * (hard - 3) ** 2, 0.08 + 0.05 * hard
        off = rng.normal(-3.3 if seen else 0.0, 0.8)                 # ... and seen files lie about 3 spreads below it
        small = hard + rng.normal(0, 0.1, k)
        r = {"group": group, "id": f"{group}{i}", "small": small.tolist(), "seen": bool(seen),
             "big": (small + usual + spread * (off + rng.normal(0, 0.4, k))).tolist()}
        if match:
            r["match"] = [float(rng.normal(3.0 if seen else 1.5, 0.7))] * k
        return r
    rows = [row("random", i, rng.random() < share) for i in range(n)]
    rows += [row("test", i, i < 30) for i in range(512)] + [row("dev", i, i < 19) for i in range(320)]
    with gzip.open(path, "wt") as f:
        json.dump({"files_total": 168385, "rows": rows}, f)
    return rows


@pytest.mark.parametrize("match", [False, True])
def test_decide_finds_the_share_and_the_files(tmp_path, match):
    rows = _fake_scores(tmp_path / "m.json.gz", np.random.default_rng(0), match=match)
    out, _ = F.decide(argparse.Namespace(scores=tmp_path / "m.json.gz", min_p=0.05, out=tmp_path / "flag.txt", copies=None))
    true_share = np.mean([r["seen"] for r in rows if r["group"] == "random"])
    assert out["groups"]["random"]["seen_share"] == pytest.approx(true_share, abs=0.015)
    flagged = {l.split(".")[0] for l in (tmp_path / "flag.txt").read_text().split()}
    for g, n in (("test", 30), ("dev", 19)):
        seen = {r["id"] for r in rows if r["group"] == g and r["seen"]}
        assert len(seen - flagged) <= 2                              # hardly any missed ...
        assert len({f for f in flagged if f.startswith(g)} - seen) <= 0.12 * out["groups"][g]["files"]      # ... and few dropped for nothing


def test_probability_is_monotone():
    g = {"seen": (0.06, np.array([-3.3]), np.array([1.0])), "unseen": (0.94, np.array([0.0]), np.array([0.7]))}
    p = F.probability_seen(np.linspace(-8, 5, 500)[:, None], g)
    assert (np.diff(p) <= 1e-12).all() and p[0] > 0.99 and p[-1] < 1e-3
