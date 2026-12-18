"""End-to-end smoke runs of rl_generate / rl_dpo / rl_grpo with a tiny fake model.

Real checkpoints and the sentence-transformer text tower are replaced by stubs,
so this exercises every line of the scripts' control flow on CPU in seconds.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rewards as R  # noqa: E402
import rl_common as C  # noqa: E402
import rl_bc, rl_dpo, rl_generate, rl_grpo  # noqa: E402,E401
import rl_policy as P  # noqa: E402
from test_rl_policy import tiny  # noqa: E402


class FakeProjector(torch.nn.Module):
    """Stand-in for PrefixProjector: (B, 16) text embedding -> (B, 8, 64) prefix."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.lin = torch.nn.Linear(16, 8 * 64)

    def forward(self, x):
        return self.lin(x).view(x.size(0), 8, 64) * 0.3


class FakeComponents(P.Components):
    def __init__(self):
        g = tiny(block=96)
        proj = FakeProjector().eval()
        for p in list(g.parameters()) + list(proj.parameters()):
            p.requires_grad_(False)
        super().__init__(clap=None, projector=proj, base_gpt=g)

    def text_emb(self, captions, device):
        return torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(hash(c) % 2**31))
                            for c in captions])

    @torch.no_grad()
    def prefix(self, captions, device):
        return self.projector(self.text_emb(captions, device))


PROMPTS = [C.Prompt(f"song {i}", R.Target(i % 12, bool(i % 2), frozenset({0, 16})), f"loc{i}") for i in range(40)]


def patch(monkeypatch):
    monkeypatch.setattr(P, "load_components", lambda *a, **k: FakeComponents())
    monkeypatch.setattr(C, "load_prompts", lambda src, split: PROMPTS[8:] if split == "train" else PROMPTS[:8])
    monkeypatch.setattr(C, "pick_device", lambda: torch.device("cpu"))    # the fakes live on CPU
    monkeypatch.setattr(C, "RewardPool", lambda workers=0: _SerialPool())


class _SerialPool:
    def __call__(self, steps, targets):
        return [C._score_one(j) for j in zip(steps, targets)]

    def close(self):
        pass


class _RandomPool(_SerialPool):
    """A random tiny model scores 0 on everything, which gives zero advantages and
    so zero gradients. Random scores make the update path actually run."""

    def __call__(self, steps, targets):
        out = super().__call__(steps, targets)
        g = torch.Generator().manual_seed(len(steps))
        for s, k in zip(out, torch.rand(len(out), generator=g).tolist()):
            s.update(key=k, instruments=k, valid=1.0, reward=k)
        return out


def run(monkeypatch, mod, argv):
    monkeypatch.setattr(sys, "argv", ["x"] + argv)
    mod.main()


def test_generate_dpo_grpo_end_to_end(monkeypatch, tmp_path):
    patch(monkeypatch)
    gen = tmp_path / "gen"
    run(monkeypatch, rl_generate, ["--split", "train", "--n", "4", "--max-steps", "40", "--batch", "16",
                                   "--save-midi", "2", "--out", str(gen)])
    summ = json.loads((gen / "summary.json").read_text())
    assert summ["n_prompts"] == 32 and "best_of_4" in summ

    # Force some pairs to exist (random tiny model rarely makes valid music).
    data = torch.load(gen / "samples.pt", weights_only=False)
    for r in data["records"]:
        if r["sample"] == 0:
            r["scores"].update(reward=1.0, valid=1.0)
    torch.save(data, gen / "samples.pt")

    for loss in ("dpo", "ipo", "rdpo"):
        out = tmp_path / loss
        run(monkeypatch, rl_dpo, ["--data", str(gen / "samples.pt"), "--loss", loss, "--alpha", "0.01",
                                  "--batch", "4", "--epochs", "1", "--log-every", "1", "--max-steps", "40", "--out", str(out)])
        assert (out / "policy_final.pt").exists()
        lines = (out / "log.jsonl").read_text().strip().splitlines()
        assert any("loss" in json.loads(l) for l in lines)

    out = tmp_path / "bc"
    run(monkeypatch, rl_bc, ["--data", str(gen / "samples.pt"), "--batch", "4", "--epochs", "2", "--log-every", "1",
                             "--lr", "1e-3", "--max-steps", "40", "--out", str(out)])
    losses = [json.loads(l)["loss"] for l in (out / "log.jsonl").read_text().splitlines() if "loss" in json.loads(l)]
    assert (out / "policy_final.pt").exists() and len(losses) == 16        # 32 captions / 4 per batch x 2 epochs
    assert sum(losses[8:]) < sum(losses[:8])         # second epoch against the first: the same samples, now likelier

    out = tmp_path / "grpo"
    run(monkeypatch, rl_grpo, ["--iters", "3", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "40",
                               "--eval-every", "2", "--save-every", "2", "--drop-flat-groups", "--out", str(out)])
    assert (out / "policy_final.pt").exists()

    # Evaluate the GRPO checkpoint (exercises the KL-to-base path).
    ev = tmp_path / "ev"
    run(monkeypatch, rl_generate, ["--split", "eval", "--n", "2", "--max-steps", "40",
                                   "--policy-ckpt", str(out / "policy_final.pt"), "--out", str(ev)])
    assert "kl_to_base" in json.loads((ev / "summary.json").read_text())
    assert "prefix_state_dict" not in torch.load(out / "policy_final.pt", weights_only=True)

    # Cloning can start from a trained policy (expert iteration); with no epochs it hands the same weights back.
    again = tmp_path / "bc_from_grpo"
    run(monkeypatch, rl_bc, ["--data", str(gen / "samples.pt"), "--batch", "4", "--epochs", "0", "--max-steps", "40",
                             "--init-ckpt", str(out / "policy_final.pt"), "--out", str(again)])
    w0, w1 = (torch.load(d / "policy_final.pt", weights_only=True)["policy_state_dict"] for d in (out, again))
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    base = torch.load(tmp_path / "bc" / "policy_final.pt", weights_only=True)["policy_state_dict"]
    assert not all(torch.equal(w0[k], base[k]) for k in w0)

    # Train the prefix projector too, continuing from the frozen-projector checkpoint.
    monkeypatch.setattr(C, "RewardPool", lambda workers=0: _RandomPool())
    pre = tmp_path / "grpo_prefix"
    run(monkeypatch, rl_grpo, ["--iters", "3", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "40",
                               "--eval-every", "2", "--save-every", "2", "--train-prefix", "--prefix-lr", "1e-3",
                               "--init-ckpt", str(out / "policy_final.pt"), "--out", str(pre)])
    ck = torch.load(pre / "policy_final.pt", weights_only=True)
    base_w = FakeComponents().projector.lin.weight
    assert not torch.equal(ck["prefix_state_dict"]["lin.weight"], base_w)      # the projector moved
    recs = [json.loads(l) for l in (pre / "log.jsonl").read_text().splitlines()]
    assert any(r.get("prefix_shift", 0) > 0 for r in recs)

    # A further run continues from it and keeps its projector; eval uses it.
    cont = tmp_path / "grpo_prefix_cont"
    run(monkeypatch, rl_grpo, ["--iters", "1", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "40",
                               "--init-ckpt", str(pre / "policy_final.pt"), "--out", str(cont)])
    ck2 = torch.load(cont / "policy_final.pt", weights_only=True)
    assert torch.equal(ck2["prefix_state_dict"]["lin.weight"], ck["prefix_state_dict"]["lin.weight"])
    ev2 = tmp_path / "ev_prefix"
    run(monkeypatch, rl_generate, ["--split", "eval", "--n", "2", "--max-steps", "40",
                                   "--policy-ckpt", str(pre / "policy_final.pt"), "--out", str(ev2)])
    assert "kl_to_base" in json.loads((ev2 / "summary.json").read_text())


def test_independent_eval_runs_and_drops_captions(monkeypatch, tmp_path):
    """The second key detector agrees with the caption on a piece that is plainly in that key."""
    import io
    import zipfile
    import pretty_midi
    import rl_independent_eval as I

    class Clap:                                     # embeds a caption by its number; every piece fits caption 1 best
        class midi_encoder:
            class config:
                block_size = 96
        text_projection = midi_projection = staticmethod(lambda x: x)

        def encode_text(self, captions, device):
            return torch.stack([torch.tensor([1.0, float(c.split()[1])]) for c in captions])

        def encode_midi(self, x):
            return torch.tensor([[1.0, 1.0]]).repeat(len(x), 1)

    comp = FakeComponents()
    comp.clap = Clap()
    monkeypatch.setattr(P, "load_components", lambda *a, **k: comp)
    monkeypatch.setattr(C, "pick_device", lambda: torch.device("cpu"))
    asked = [C.Prompt(f"song {i}", R.Target(t, False), f"loc{i}") for i, t in ((0, 0), (1, 7), (2, 0))]
    monkeypatch.setattr(C, "usable_prompts", lambda src: (tuple(asked), ()))
    pm = pretty_midi.PrettyMIDI()
    pm.instruments.append(pretty_midi.Instrument(0))
    for i, p in enumerate([60, 64, 67, 72, 65, 69, 72, 67, 71, 74, 60, 64, 67, 60, 64, 67]):        # C major
        pm.instruments[0].notes.append(pretty_midi.Note(80, p, i * .5, i * .5 + .5))
    b = io.BytesIO()
    pm.write(b)
    (tmp_path / "r").mkdir()
    with zipfile.ZipFile(tmp_path / "r" / "midi.zip", "w") as z:
        idx = [{"name": f"{i}_{j}.mid", "prompt": i, "sample": j, "location": q.location, "caption": q.caption}
               for i, q in enumerate(asked) for j in range(2)]
        z.writestr("index.json", json.dumps(idx))
        for r in idx:
            z.writestr(r["name"], b"not a midi file" if r["name"] == "0_1.mid" else b.getvalue())
    (tmp_path / "drop.txt").write_text("loc2\n")
    run(monkeypatch, I, [str(tmp_path / "r"), "--drop", str(tmp_path / "drop.txt"), "--workers", "1"])
    o = json.loads((tmp_path / "r" / "independent.json").read_text())
    assert o["n"] == 4 and o["n_captions"] == 2
    assert [r["key_kk"] for r in o["rows"]] == [1.0, 0.0, 0.0, 0.0]          # C major asked for; a broken file; G major twice
    assert [r["own_top1"] for r in o["rows"]] == [0.0, 0.0, 1.0, 1.0]


def test_grpo_continues_where_it_was_cut_off(monkeypatch, tmp_path):
    """A run stopped after a saved state and started again ends with the same weights as an uninterrupted one."""
    patch(monkeypatch)
    monkeypatch.setattr(C, "RewardPool", lambda workers=0: _RandomPool())
    args = ["--iters", "6", "--prompts-per-iter", "4", "--group", "4", "--max-steps", "24", "--lr", "1e-3", "--lr-end", "0.1", "--hard", "1",
            "--eval-every", "100", "--save-every", "100", "--state-every", "2", "--train-prefix"]
    run(monkeypatch, rl_grpo, args + ["--out", str(tmp_path / "whole")])

    class Stop(Exception):
        pass
    real, calls = rl_grpo.grpo_update, []

    def stop_in_fifth(*a, **k):
        calls.append(1)
        if len(calls) == 5:
            raise Stop
        return real(*a, **k)
    monkeypatch.setattr(rl_grpo, "grpo_update", stop_in_fifth)
    try:
        run(monkeypatch, rl_grpo, args + ["--out", str(tmp_path / "cut")])
        assert False, "should have stopped"
    except Stop:
        pass
    assert (tmp_path / "cut" / "state.pt").exists() and not (tmp_path / "cut" / "policy_final.pt").exists()
    monkeypatch.setattr(rl_grpo, "grpo_update", real)
    run(monkeypatch, rl_grpo, args + ["--out", str(tmp_path / "cut")])
    a, b = (torch.load(tmp_path / d / "policy_final.pt", weights_only=True) for d in ("whole", "cut"))
    for part in ("policy_state_dict", "prefix_state_dict"):
        assert all(torch.equal(a[part][k], b[part][k]) for k in a[part])
    assert not (tmp_path / "cut" / "state.pt").exists()
    lrs = [json.loads(l)["lr"] for l in (tmp_path / "whole" / "log.jsonl").read_text().splitlines() if "loss" in json.loads(l)]
    assert lrs[0] == 1e-3 and abs(lrs[-1] - 1e-4) < 1e-9 and lrs == sorted(lrs, reverse=True)
    before = (tmp_path / "cut" / "log.jsonl").read_text()
    run(monkeypatch, rl_grpo, args + ["--out", str(tmp_path / "cut")])           # a finished run does nothing
    assert (tmp_path / "cut" / "log.jsonl").read_text() == before


def test_dev_scores_cover_every_caption_in_portions():
    comp, seen = FakeComponents(), []

    def prefix_of(caps):
        seen.append(caps)
        return comp.prefix(caps, "cpu")
    torch.manual_seed(0)
    out = C.dev_scores(comp.base_gpt, prefix_of, PROMPTS[:8], _RandomPool(), 24, n=2, at_once=3)
    assert [len(c) for c in seen] == [6, 6, 4] and [c for part in seen for c in part] == [q.caption for q in PROMPTS[:8] for _ in range(2)]
    assert {"eval_reward", "eval_key_major", "eval_key_minor", "eval_length"} <= set(out) and 0 < out["eval_length"] <= 24
