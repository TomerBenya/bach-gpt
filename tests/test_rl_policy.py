"""Correctness tests for the RL policy plumbing, on a tiny random CompoundGPT."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compound import AXIS_SIZES, N_AXES, SENTINELS, STEP_EOS, STEP_NOTE, STEP_PAD  # noqa: E402
from compound_model import CompoundGPT, CompoundGPTConfig  # noqa: E402
import rl_policy as P  # noqa: E402


def tiny(seed=0, block=96):
    torch.manual_seed(seed)
    g = CompoundGPT(CompoundGPTConfig(block_size=block, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0))
    g.eval()
    return g


def prefix(B, K=8, d=64, seed=1):
    torch.manual_seed(seed)
    return torch.randn(B, K, d) * 0.5


def test_step_decoder_matches_full_forward():
    g = tiny()
    steps = P.canonicalize(torch.stack([torch.randint(0, n, (2, 9)) for n in AXIS_SIZES], -1))
    x = torch.cat([torch.randn(2, 12, 64), P.step_embeds(g, steps)], 1)
    full = P.forward_full(g, x)
    dec = P.StepDecoder(g, 2, 21)
    got = [dec.forward(x[:, :12])]
    for t in range(9):
        assert torch.allclose(dec.embed(steps[:, t]), x[:, 12 + t:13 + t], atol=1e-6)
        got.append(dec.forward(dec.embed(steps[:, t])))
    for t, l in enumerate(got):
        for a, n in enumerate(AXIS_SIZES):
            assert torch.allclose(l[:, a, :n], full[a][:, 11 + t], atol=1e-5)
            assert (l[:, a, n:] == float("-inf")).all()


def test_builtin_attention_matches_the_explicit_one():
    """The branch used for speed against the one that returns the weights, with and without a cache."""
    from model import CausalSelfAttention
    torch.manual_seed(0)
    att = CausalSelfAttention(64, 4, 32, 0.0).eval()
    x = torch.randn(3, 20, 64)
    slow, _, _ = att(x, return_attn=True)
    fast, w, kv = att(x, use_cache=True)
    assert w is None and torch.allclose(slow, fast, atol=1e-6)
    _, _, past = att(x[:, :7], use_cache=True)
    for n in (1, 13):
        part, _, _ = att(x[:, 7:7 + n], past_kv=past)
        assert torch.allclose(part, slow[:, 7:7 + n], atol=1e-6)


def test_draw_follows_the_distribution():
    torch.manual_seed(0)
    p = torch.tensor([[0.5, 0.3, 0.15, 0.05, 0.0], [0.01, 0.0, 0.0, 0.0, 0.99]])
    n = 200000
    d = P.draw(p.log().expand(n, 2, 5))
    freq = torch.stack([torch.bincount(d[:, r], minlength=5) / n for r in (0, 1)])
    assert (freq[p == 0] == 0).all()
    assert torch.allclose(freq, p, atol=0.005)


def test_truncation_only_keeps_the_top_tokens():
    """Top-k and top-p on the joint (padded) logits behave as they would on each axis alone."""
    torch.manual_seed(0)
    l = torch.randn(4, 3, 10)
    l[:, 1, 6:] = float("-inf")                       # an axis with 6 values, padded to 10
    for k, q in ((3, 1.0), (0, 0.7), (4, 0.8), (8, 1.0)):
        joint = P._process_logits(l, 0.9, k, q)
        assert torch.allclose(joint[:, 1, :6].softmax(-1), P._process_logits(l[:, 1, :6], 0.9, k, q).softmax(-1))
        assert (joint[:, 1, 6:] == float("-inf")).all()


def test_sampler_logp_equals_teacher_forced_logp():
    """THE critical GRPO invariant: importance ratio is exactly 1 at the old policy."""
    g = tiny()
    pre = prefix(6)
    torch.manual_seed(3)
    ro = P.sample(g, pre, max_steps=60)
    tf = P.sequence_logprob(g, pre, ro.steps, ro.mask)
    assert ro.mask.any()
    assert torch.allclose(tf, ro.logp, atol=1e-4), (tf - ro.logp).abs().max()


def test_rollouts_are_canonical_and_terminate_cleanly():
    g = tiny()
    torch.manual_seed(4)
    ro = P.sample(g, prefix(8), max_steps=60)
    assert torch.equal(P.canonicalize(ro.steps), ro.steps)
    for b in range(ro.steps.size(0)):
        n = int(ro.mask[b].sum())
        assert ro.mask[b, :n].all() and not ro.mask[b, n:].any()        # contiguous prefix
        types = ro.steps[b, :n, 0]
        assert not ((types == STEP_EOS) | (types == STEP_PAD))[:-1].any()  # terminal only at end
        assert (ro.steps[b, n:, 0] == STEP_PAD).all()


def test_logprob_sums_only_active_axes():
    g = tiny()
    pre = prefix(1)
    s = torch.tensor(SENTINELS).clone()
    s[0] = STEP_EOS                                   # EOS: only the step axis is active
    steps = s.view(1, 1, N_AXES)
    lp = P.sequence_logprob(g, pre, steps, torch.ones(1, 1, dtype=torch.bool))
    x = torch.cat([pre, P.step_embeds(g, P.bos_steps(1, "cpu"))], 1)
    logits = P.forward_full(g, x)
    expected = torch.log_softmax(logits[0][0, -1], -1)[STEP_EOS]
    assert torch.allclose(lp[0, 0], expected, atol=1e-5)


def test_sequence_logprob_has_gradients():
    g = tiny()
    for p in g.parameters():
        p.requires_grad_(True)
    torch.manual_seed(5)
    ro = P.sample(g, prefix(2), max_steps=20)
    lp = P.sequence_logprob(g, prefix(2), ro.steps, ro.mask)
    lp.sum().backward()
    assert g.heads[0].weight.grad is not None and g.heads[0].weight.grad.abs().sum() > 0
