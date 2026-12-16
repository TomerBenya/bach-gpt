"""Our Text2midi decoder must compute what the released model code computes."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import text2midi as T  # noqa: E402


def released_attention(q, k, v, heads):
    """The authors' MultiHeadSelfAttention.forward, reduced to the part that matters."""
    b, n, _ = q.size()
    q, k, v = map(lambda t: t.contiguous().view(b, heads, n, -1), (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.contiguous().view(b, n, -1)


def tiny(n_train):
    torch.manual_seed(0)
    m = T.Text2MidiDecoder(n_vocab=30, d=32, heads=4, layers=3, ff=48, n_train=n_train, n_pe=8).eval()
    torch.nn.init.normal_(m.pos_encoder.pe, std=0.1)
    return m


@pytest.mark.parametrize("n", [1, 2, 7, 24, 31])
def test_released_windows_equal_the_released_code(n):
    q, k, v = torch.randn(3, 2, n, 32).unbind(0)
    assert torch.allclose(T.windowed_attention(q, k, v, 4, n), released_attention(q, k, v, 4), atol=1e-6)


def test_trained_windows_equal_the_released_code_on_a_padded_sequence():
    """Training ran the released code on sequences padded to n_train; padding must not matter."""
    n_train, t = 23, 15
    q, k, v = torch.randn(3, 2, n_train, 32).unbind(0)
    full = released_attention(q, k, v, 4)
    got = T.windowed_attention(q[:, :t], k[:, :t], v[:, :t], 4, n_train)
    assert torch.allclose(got, full[:, :t], atol=1e-6)


@pytest.mark.parametrize("n_train", [23, 24, 40])     # windows that do and do not line up with tokens
def test_cached_decoding_equals_full_forward(n_train):
    m = tiny(n_train)
    toks = torch.randint(0, 30, (3, n_train))
    mem = torch.randn(3, 6, 32)
    mask = torch.tensor([[1] * 6, [1] * 4 + [0] * 2, [1] * 5 + [0]])
    with torch.no_grad():
        full = m(toks, mem, mask, windows="trained")
        dec = T.CachedDecoder(m, mem, mask)
        step = torch.stack([dec.step(toks[:, t]) for t in range(n_train)], 1)
    assert torch.allclose(step, full, atol=1e-5)


def test_batched_captions_equal_one_at_a_time():
    """The authors run one caption at a time; a padded batch must give the same logits."""
    m = tiny(24)
    toks = torch.randint(0, 30, (2, 10))
    mem = torch.randn(2, 6, 32)
    mask = torch.tensor([[1] * 6, [1] * 3 + [0] * 3])
    with torch.no_grad():
        for w in ("trained", "released"):
            both = m(toks, mem, mask, windows=w)
            alone = m(toks[1:], mem[1:, :3], None, windows=w)
            assert torch.allclose(both[1:], alone, atol=1e-5)


def test_the_two_modes_differ_and_sampling_runs():
    m = tiny(24)
    toks = torch.randint(0, 30, (2, 20))
    mem = torch.randn(2, 5, 32)
    with torch.no_grad():
        a, b = m(toks, mem, windows="trained"), m(toks, mem, windows="released")
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-3)
    for w in ("trained", "released"):
        torch.manual_seed(1)
        out = T.sample(m, mem, None, max_len=12, windows=w)
        assert out.shape == (2, 12) and int(out.max()) < 30


def test_released_sampling_uses_the_growing_sequence():
    """Greedy-ish check: at very low temperature the sampler follows the released forward's argmax."""
    m = tiny(24)
    mem = torch.randn(1, 5, 32)
    out = T.sample(m, mem, None, max_len=8, temperature=1e-4, windows="released")
    seq = torch.tensor([[T.BOS]])
    with torch.no_grad():
        for t in range(8):
            nxt = m(seq, mem, windows="released")[:, -1].argmax(-1)
            assert int(nxt) == int(out[0, t])
            seq = torch.cat([seq, nxt[:, None]], 1)
