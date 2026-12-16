"""GRPO on Text2midi: exact log-probabilities, the same update as for our own model, and the script end to end."""
import concurrent.futures
import copy
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rewards as R  # noqa: E402
import rl_common as C  # noqa: E402
import rl_grpo as G  # noqa: E402
import rl_t2m  # noqa: E402
import text2midi as T  # noqa: E402
from test_text2midi import tiny  # noqa: E402

MEM = torch.randn(3, 6, 32, generator=torch.Generator().manual_seed(5))
MASK = torch.tensor([[1] * 6, [1] * 4 + [0] * 2, [1] * 5 + [0]])


@pytest.mark.parametrize("n_train", [23, 40])          # windows that do and do not line up with tokens
def test_recorded_logprobs_are_the_ones_the_trainer_computes(n_train):
    m, n = tiny(n_train), 8
    torch.manual_seed(0)
    ro = T.rollout(m, MEM, MASK, max_len=22, group=n)
    own = torch.arange(3 * n) // n
    lp = T.token_logprob(m, MEM[own], MASK[own], ro.steps, ro.mask)
    assert torch.allclose(lp, ro.logp, atol=1e-4)
    ended = [b for b in range(3 * n) if (ro.steps[b] == T.EOS).any()]
    assert 0 < len(ended) < 3 * n                      # this model ends 45% of its pieces: both kinds occur
    for b in ended:
        e = int((ro.steps[b] == T.EOS).nonzero()[0])
        assert ro.mask[b].sum() == e + 1 and (ro.steps[b, e + 1:] == T.PAD).all() and (ro.logp[b, e + 1:] == 0).all()
        assert ro.step_lists()[b][-1] == T.EOS


def test_pieces_that_share_a_caption_decode_like_separate_ones():
    m = tiny(24)
    toks = torch.randint(0, 30, (6, 20))
    with torch.no_grad():
        shared = T.CachedDecoder(m, MEM, MASK, group=2)
        alone = T.CachedDecoder(m, MEM.repeat_interleave(2, 0), MASK.repeat_interleave(2, 0))
        for t in range(20):
            assert torch.allclose(shared.step(toks[:, t]), alone.step(toks[:, t]), atol=1e-5)


def test_sampling_follows_the_distribution_of_the_model():
    """First token: 20,000 draws against the exact probabilities."""
    m = tiny(24)
    torch.manual_seed(0)
    ro = T.rollout(m, MEM[:1], MASK[:1], max_len=1, group=20_000)
    with torch.no_grad():
        want = m(torch.tensor([[T.BOS]]), MEM[:1], MASK[:1])[0, 0].softmax(-1)
    got = torch.bincount(ro.steps[:, 0], minlength=30) / 20_000
    assert (got - want).abs().max() < 0.015
    assert torch.allclose(ro.logp[:, 0].exp(), want[ro.steps[:, 0]], atol=1e-5)


def update_once(micro, agg):
    m = tiny(40)
    ref = copy.deepcopy(m)
    params = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=1.0)              # plain SGD shows the gradient itself
    own = torch.arange(12) // 4
    torch.manual_seed(1)
    ro = T.rollout(m, MEM, MASK, max_len=22, group=4)
    adv, _ = G.group_advantages(torch.rand(12), 4)
    with torch.no_grad():
        ref_lp = T.token_logprob(ref, MEM[own], MASK[own], ro.steps, ro.mask)
    st = G.clipped_update(lambda i: T.token_logprob(m, MEM[own[i]], MASK[own[i]], ro.steps[i], ro.mask[i]),
                          ref_lp, ro.logp, ro.mask, adv, opt, params, G.GRPOConfig(agg=agg, minibatches=2), micro)
    return torch.cat([q.detach().flatten() for q in params]), st


@pytest.mark.parametrize("agg", ["token", "seq"])
def test_micro_batches_do_not_change_the_update(agg):
    (whole, a), (parts, b) = update_once(0, agg), update_once(2, agg)
    start = torch.cat([q.detach().flatten() for q in tiny(40).parameters() if q.requires_grad])
    assert (whole - start).abs().max() > 1e-3          # something was learned
    assert torch.allclose(whole, parts, atol=2e-5)
    assert all(abs(a[k] - b[k]) < 1e-4 for k in ("loss", "kl", "clip_frac", "ratio_max"))
    assert a["logp_gap"] < 1e-5 and b["logp_gap"] < 1e-5


def test_grpo_raises_a_toy_reward():
    """Reward: share of tokens that are token 7."""
    torch.manual_seed(0)
    m, ref = tiny(40), tiny(40)
    params = [q for q in m.parameters() if q.requires_grad]
    opt, own = torch.optim.AdamW(params, lr=3e-3), torch.arange(24) // 8

    def play():
        ro = T.rollout(m, MEM, MASK, max_len=22, group=8)
        return ro, ((ro.steps == 7) & ro.mask).sum(1) / ro.mask.sum(1)

    before = torch.stack([play()[1].mean() for _ in range(5)]).mean()
    for _ in range(25):
        ro, r = play()
        adv, _ = G.group_advantages(r, 8)
        with torch.no_grad():
            ref_lp = T.token_logprob(ref, MEM[own], MASK[own], ro.steps, ro.mask)
        G.clipped_update(lambda i: T.token_logprob(m, MEM[own[i]], MASK[own[i]], ro.steps[i], ro.mask[i]),
                         ref_lp, ro.logp, ro.mask, adv, opt, params, G.GRPOConfig(), 6)
    after = torch.stack([play()[1].mean() for _ in range(5)]).mean()
    assert after > before + 0.1, (before, after)


# --- The scripts, with a tiny model, fake captions and a toy score -----------------------------------------

PROMPTS = [C.Prompt(f"song {i}", R.Target(i % 12, False, frozenset({0})), f"loc{i}") for i in range(20)]


class SerialPool:
    def __init__(self, *_):
        pass

    def map(self, f, jobs, chunksize=1):
        return iter([f(j) for j in jobs])

    def shutdown(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def toy_score(args):
    tokens, _ = args
    r = sum(t == 7 for t in tokens) / len(tokens)
    return b"midi", {"reward": r, "key": r, "key_exact": float(r > .1), "instruments": r, "valid": 1.0}


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(T, "load", lambda *a, **k: (tiny(40), None, None))
    monkeypatch.setattr(T, "remi_tokenizer", lambda: range(30))
    monkeypatch.setattr(T, "encode_captions", lambda enc, tok, caps, dev: (
        torch.stack([MEM[int(c.split()[1]) % 3] for c in caps]), torch.stack([MASK[int(c.split()[1]) % 3] for c in caps])))
    monkeypatch.setattr(T, "score_tokens", toy_score)
    monkeypatch.setattr(rl_t2m, "ProcessPoolExecutor", SerialPool)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", SerialPool)
    monkeypatch.setattr(C, "load_prompts", lambda src, split: PROMPTS[8:] if split == "train" else PROMPTS[:8])
    monkeypatch.setattr(C, "pick_device", lambda: torch.device("cpu"))

    def run(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, argv)])
        mod.main()
    return run


def weights(path):
    return torch.load(path, weights_only=True)["policy_state_dict"]


def test_train_resume_and_evaluate(fakes, tmp_path):
    opts = ["--prompts-per-iter", 3, "--group", 4, "--max-len", 20, "--lr", 1e-3, "--eval-every", 2, "--save-every", 2,
            "--micro", 5]
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    fakes(rl_t2m, "--iters", 4, "--out", whole, *opts)
    log = [json.loads(x) for x in (whole / "log.jsonl").read_text().splitlines()]
    assert [x["iter"] for x in log if "eval_reward" in x] == [0, 2, 4] and [x["iter"] for x in log if "loss" in x] == [1, 2, 3, 4]
    assert all(x["logp_gap"] < 1e-4 for x in log if "loss" in x)
    assert not (whole / "state.pt").exists()           # only needed while the run is going

    real_save = torch.save                             # stop the second run right after it saved its state at iteration 2

    def stop_after_state(obj, path):
        real_save(obj, path)
        if "opt" in obj:
            raise KeyboardInterrupt
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch, "save", stop_after_state)
        with pytest.raises(KeyboardInterrupt):
            fakes(rl_t2m, "--iters", 4, "--out", cut, *opts)
    (cut / "state.tmp").rename(cut / "state.pt")
    fakes(rl_t2m, "--iters", 4, "--out", cut, *opts)
    a, b = weights(whole / "policy_final.pt"), weights(cut / "policy_final.pt")
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)               # interrupted or not: the same model
    assert any(not torch.equal(a[k], v) for k, v in tiny(40).state_dict().items())

    sample = ["--split", "test", "--n", 3, "--batch", 7, "--max-len", 20]
    fakes(T, *sample, "--policy-ckpt", whole / "policy_final.pt", "--out", tmp_path / "ev")
    s = json.loads((tmp_path / "ev" / "summary.json").read_text())
    assert s["n_prompts"] == 8 and s["n_per_prompt"] == 3 and s["model"].endswith("policy_final.pt") and s["kl_to_base"] != 0
    recs = torch.load(tmp_path / "ev" / "samples.pt", weights_only=False)["records"]
    assert [(r["prompt"], r["sample"]) for r in recs] == [(i, j) for i in range(8) for j in range(3)]
    fakes(T, *sample, "--out", tmp_path / "base")
    assert "kl_to_base" not in json.loads((tmp_path / "base" / "summary.json").read_text())
