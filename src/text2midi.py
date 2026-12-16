"""Baseline: sample from the public Text2midi checkpoint (amaai-lab/text2midi, AAAI 2025).

  python src/text2midi.py --split test --n 4 --windows trained  --out runs/t2m_trained
  python src/text2midi.py --split test --n 1 --windows released --out runs/t2m_released
  python src/text2midi.py --split test --n 8 --policy-ckpt runs/t2m_grpo_s0/policy_final.pt --out ...    # after rl_t2m.py

Output is the same samples.pt / summary.json as rl_generate.py, with MIDI bytes instead of
compound steps, so both systems are scored by the same code.

Why there are two modes. Two details of the released model code decide how it must be run:

1. Self-attention splits heads with view(b, heads, n, -1) and no transpose. "Head" h is then
   not a slice of every token but the h-th eighth of the sequence, cut into 96-dim pieces
   (8 per token). Each window of n consecutive pieces is causal, and nothing attends across
   windows. Where the windows fall depends on the length n.
2. Training padded every sequence to n = 2047, so windows were fixed blocks of 2047 pieces
   (256 tokens). The released generate() runs on the growing sequence instead, so the newest
   token only sees the last n/8 tokens: 10 tokens of context at step 80, not 80.

  released : n = current length, exactly the authors' generate(). No cache is possible.
  trained  : n = 2047 at every step, as in training. Cached, so it is also much faster.

The table `pe` is indexed by batch slot, not by position, and holds random numbers (it was
overwritten by the weight init). The authors generate one caption at a time, which adds row 0
to every token, so row 0 is used for every sample here.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_policy import Rollout, draw

ROOT = Path(__file__).resolve().parents[1]
PAD, BOS, EOS = 0, 1, 2
N_TRAIN = 2047                     # decoder length in training (2048 tokens, shifted by one)


# --- Model (parameter names match the released checkpoint) -------------------------

def windowed_attention(q, k, v, heads: int, n: int):
    """Causal attention inside windows of n consecutive pieces. q, k, v: (B, T, d).

    n == T is the released code path; n == N_TRAIN is what the model was trained with.
    """
    B, T, d = q.shape
    dh = d // heads
    W = -(-heads * T // n)                              # windows needed to cover all pieces
    pad = W * n - heads * T

    def cut(x):
        return F.pad(x.reshape(B, heads * T, dh), (0, 0, 0, pad)).view(B, W, n, dh)

    out = F.scaled_dot_product_attention(cut(q), cut(k), cut(v), is_causal=True)
    return out.reshape(B, W * n, dh)[:, : heads * T].reshape(B, T, d)


class _SelfAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.to_qkv = nn.Linear(d, 3 * d, bias=False)
        self.to_out = nn.Linear(d, d, bias=False)


class _Layer(nn.Module):
    """Post-norm decoder layer: windowed self-attention, normal cross-attention, ReLU feed-forward."""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.self_attn = _SelfAttention(d)
        self.multihead_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def memory_kv(self, mem):
        """Cross-attention keys and values, (B, heads, S, dh) each; constant during sampling."""
        m = self.multihead_attn
        _, wk, wv = m.in_proj_weight.chunk(3)
        _, bk, bv = m.in_proj_bias.chunk(3)
        B, S, d = mem.shape
        return tuple(F.linear(mem, w, b).view(B, S, self.heads, d // self.heads).transpose(1, 2)
                     for w, b in ((wk, bk), (wv, bv)))

    def cross(self, x, kv, mem_mask):
        m = self.multihead_attn
        B, T, d = x.shape
        q = F.linear(x, m.in_proj_weight[:d], m.in_proj_bias[:d]).view(B, T, self.heads, d // self.heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=mem_mask)
        return m.out_proj(out.transpose(1, 2).reshape(B, T, d))

    def after_self_attention(self, x, sa, kv, mem_mask):
        x = self.norm1(x + self.self_attn.to_out(sa))
        x = self.norm2(x + self.cross(x, kv, mem_mask))
        return self.norm3(x + self.linear2(F.relu(self.linear1(x))))


class Text2MidiDecoder(nn.Module):
    def __init__(self, n_vocab=524, d=768, heads=8, layers=18, ff=1024, n_train=N_TRAIN, n_pe=2048):
        super().__init__()
        self.d, self.heads, self.n_train = d, heads, n_train
        self.input_emb = nn.Embedding(n_vocab, d)
        self.pos_encoder = nn.Module()
        self.pos_encoder.pe = nn.Parameter(torch.zeros(n_pe, 1, d), requires_grad=False)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(_Layer(d, heads, ff) for _ in range(layers))
        self.decoder.norm = nn.LayerNorm(d)
        self.projection = nn.Linear(d, n_vocab)

    def embed(self, tokens):
        return self.input_emb(tokens) * math.sqrt(self.d) + self.pos_encoder.pe[0]

    @staticmethod
    def mask4(mem_mask):
        return None if mem_mask is None else mem_mask.bool()[:, None, None, :]

    def forward(self, tokens, memory, mem_mask=None, windows: str = "trained"):
        """Logits (B, T, V) for every position. tokens: (B, T) starting with BOS."""
        n = tokens.size(1) if windows == "released" else self.n_train
        x, mm = self.embed(tokens), self.mask4(mem_mask)
        for layer in self.decoder.layers:
            q, k, v = layer.self_attn.to_qkv(x).chunk(3, dim=-1)
            x = layer.after_self_attention(x, windowed_attention(q, k, v, self.heads, n), layer.memory_kv(memory), mm)
        return self.projection(self.decoder.norm(x))


class CachedDecoder:
    """Token-by-token decoding with the windows the model was trained with, for `group` pieces per caption.

    A window never looks back past its own start, so the cache holds at most one window
    (2047 pieces) plus the pieces of the token that crosses into the next one.
    """

    def __init__(self, model: Text2MidiDecoder, memory, mem_mask=None, group: int = 1):
        self.m, self.H, self.N, self.group = model, model.heads, model.n_train, group
        self.B = memory.size(0) * group
        size = (self.B, 1, self.N + 2 * self.H, model.d // model.heads)
        self.kv = [(memory.new_zeros(size), memory.new_zeros(size)) for _ in model.decoder.layers]
        self.mem = [layer.memory_kv(memory) for layer in model.decoder.layers]
        self.mm = model.mask4(mem_mask)
        self.base = 0                                   # index of the piece in cache slot 0
        self.t = 0

    def step(self, tok):
        """tok: (B,) token at position t, the pieces of one caption next to each other. Returns (B, V) logits for t + 1."""
        m, H, N = self.m, self.H, self.N
        p0 = H * self.t                                 # this token's pieces are p0 .. p0 + H - 1
        start = p0 // N * N                             # start of the window its first piece is in
        if start > self.base:                           # a new window began: drop the old one
            src, cnt = start - self.base, p0 - start
            for cache in (c for kv in self.kv for c in kv if cnt):
                cache[:, :, :cnt] = cache[:, :, src:src + cnt].clone()
            self.base = start
        lo, hi = p0 - self.base, p0 - self.base + H
        p = torch.arange(p0, p0 + H, device=tok.device)[:, None]
        c = torch.arange(self.base, p0 + H, device=tok.device)[None]
        mask = (c <= p) & (c >= p // N * N)
        x = m.embed(tok).view(-1, self.group, m.d)      # (captions, group, d): cross-attention reads each caption once
        for layer, (K, V), mem in zip(m.decoder.layers, self.kv, self.mem):
            q, k, v = (y.reshape(self.B, 1, H, -1) for y in layer.self_attn.to_qkv(x).chunk(3, dim=-1))
            K[:, :, lo:hi], V[:, :, lo:hi] = k, v
            sa = F.scaled_dot_product_attention(q, K[:, :, :hi], V[:, :, :hi], attn_mask=mask)
            x = layer.after_self_attention(x, sa.reshape(x.shape), mem, self.mm)
        self.t += 1
        return m.projection(m.decoder.norm(x)).view(self.B, -1)


def _draw(logits, temperature):
    """One token per row and its log-probability under the distribution it was drawn from."""
    lp = F.log_softmax(logits.float() / temperature, dim=-1)
    tok = draw(lp)
    return tok, lp.gather(-1, tok[:, None]).squeeze(-1)


@torch.no_grad()
def rollout(model: Text2MidiDecoder, memory, mem_mask, max_len=2000, temperature=1.0, group=1) -> Rollout:
    """`group` pieces per caption with the windows of training, and the log-probability of every token.

    A piece ends at EOS and is PAD from there on. The authors' generate() goes on sampling after EOS, but the model
    then writes nothing but PAD (363 of 363 pieces), so this changes nothing.
    """
    B = memory.size(0) * group
    dec = CachedDecoder(model, memory, mem_mask, group)
    tok = torch.full((B,), BOS, dtype=torch.long, device=memory.device)
    done = torch.zeros(B, dtype=torch.bool, device=memory.device)
    toks, logps, real = [], [], []
    for t in range(max_len):
        tok, lp = _draw(dec.step(tok), temperature)
        tok = tok.masked_fill(done, PAD)
        toks.append(tok)
        logps.append(lp.masked_fill(done, 0.0))
        real.append(~done)
        done = done | (tok == EOS)
        if t % 64 == 63 and bool(done.all()):           # asking the GPU every step would slow it down
            break
    return Rollout(torch.stack(toks, 1), torch.stack(real, 1), torch.stack(logps, 1))


def token_logprob(model: Text2MidiDecoder, memory, mem_mask, tokens, mask, temperature=1.0):
    """Log-probability of every token of finished pieces, (B, T), 0 where mask is False. Differentiable.
    memory and mem_mask hold one row per piece."""
    inp = torch.cat([torch.full_like(tokens[:, :1], BOS), tokens[:, :-1]], dim=1)
    lp = F.log_softmax(model(inp, memory, mem_mask).float() / temperature, dim=-1)
    return lp.gather(-1, tokens[..., None]).squeeze(-1) * mask


@torch.no_grad()
def sample(model: Text2MidiDecoder, memory, mem_mask, max_len=2000, temperature=1.0, windows="trained", group=1):
    """(captions * group, max_len) tokens, BOS excluded. "released" follows the authors' generate() and never stops early."""
    if windows == "trained":
        return rollout(model, memory, mem_mask, max_len, temperature, group).steps
    memory = memory.repeat_interleave(group, 0)
    mm = model.mask4(None if mem_mask is None else mem_mask.repeat_interleave(group, 0))
    seq = torch.full((memory.size(0), 1), BOS, dtype=torch.long, device=memory.device)
    mem = [layer.memory_kv(memory) for layer in model.decoder.layers]
    for _ in range(max_len):
        x = model.embed(seq)
        for layer, kv in zip(model.decoder.layers, mem):
            q, k, v = layer.self_attn.to_qkv(x).chunk(3, dim=-1)
            x = layer.after_self_attention(x, windowed_attention(q, k, v, model.heads, seq.size(1)), kv, mm)
        tok, _ = _draw(model.projection(model.decoder.norm(x[:, -1])), temperature)
        seq = torch.cat([seq, tok[:, None]], 1)
    return seq[:, 1:]


# --- Loading and decoding to MIDI ----------------------------------------------------

def load(ckpt="ext/text2midi/pytorch_model.bin", t5_dir="ext/flan_t5_base", device="cpu"):
    """(decoder, T5 encoder, T5 tokenizer). The checkpoint contains the frozen T5 encoder too."""
    from transformers import AutoTokenizer, T5Config, T5EncoderModel
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    dec_sd = {k: v for k, v in sd.items() if not k.startswith("encoder.")}
    dec = Text2MidiDecoder(n_vocab=dec_sd["input_emb.weight"].size(0))
    dec.load_state_dict(dec_sd, strict=True)
    enc = T5EncoderModel(T5Config.from_pretrained(t5_dir))
    enc.load_state_dict(enc_sd, strict=True)
    tok = AutoTokenizer.from_pretrained(t5_dir)
    return dec.to(device).eval(), enc.to(device).eval(), tok


@torch.no_grad()
def encode_captions(enc, tok, captions: List[str], device):
    b = tok(captions, return_tensors="pt", padding=True, truncation=True).to(device)
    return enc(input_ids=b.input_ids, attention_mask=b.attention_mask).last_hidden_state, b.attention_mask


def remi_tokenizer():
    """The authors' REMI tokenizer, rebuilt from the settings in their build_vocab_remi.py
    (the published file is a pickle, which would run code when loaded)."""
    ext = str(ROOT / "ext" / "site")                    # pip install --target ext/site miditok==3.0.3 ...
    if ext not in sys.path:
        sys.path.append(ext)
    from miditok import REMI, TokenizerConfig
    return REMI(TokenizerConfig(
        pitch_range=(21, 109), beat_res={(0, 1): 12, (1, 2): 4, (2, 4): 2, (4, 8): 1}, num_velocities=32,
        special_tokens=["PAD", "BOS", "EOS", "MASK"], use_chords=False, use_rests=False, use_tempos=True,
        use_time_signatures=True, use_programs=True, num_tempos=32, tempo_range=(40, 250)))


def tokens_to_midi(remi, tokens: List[int]) -> bytes:
    try:
        return remi.decode(tokens).dumps_midi()
    except Exception:
        return b""


def score_midi(args):
    """Our verifier on MIDI bytes; unreadable or empty output scores like an empty piece."""
    import pretty_midi
    import rewards as R
    data, target = args
    try:
        pm = pretty_midi.PrettyMIDI(io.BytesIO(data))
    except Exception:
        pm = pretty_midi.PrettyMIDI()
    return R.reward(pm, target).as_dict()


_REMI = None


def score_tokens(args):
    """(tokens, target) -> (MIDI bytes, scores). For worker processes: each one builds the tokenizer once."""
    global _REMI
    if _REMI is None:
        _REMI = remi_tokenizer()
    midi = tokens_to_midi(_REMI, args[0])
    return midi, score_midi((midi, args[1]))


@torch.no_grad()
def kl_to_base(policy, base, memory, mem_mask, tokens, group, micro=16) -> List[float]:
    """log policy - log base of each piece: at temperature 1 an unbiased estimate of KL(policy || base) in nats."""
    ended = (tokens == EOS).cumsum(1) - (tokens == EOS).int() > 0          # True after the first EOS
    out = []
    for i in torch.arange(len(tokens), device=tokens.device).split(micro):
        args = (memory[i // group], mem_mask[i // group], tokens[i], ~ended[i])
        out += (token_logprob(policy, *args).sum(1) - token_logprob(base, *args).sum(1)).tolist()
    return out


def main():
    import rl_common as C
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--n-prompts", type=int, default=0)
    p.add_argument("--n", type=int, default=1, help="samples per caption")
    p.add_argument("--windows", choices=["trained", "released"], default="trained")
    p.add_argument("--temperature", type=float, default=1.0, help="the model card uses 1.0, the authors' test code 0.9")
    p.add_argument("--max-len", type=int, default=2000, help="tokens; 2000 in the paper and the model card")
    p.add_argument("--policy-ckpt", help="decoder trained by rl_t2m.py; omit for the public model")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from concurrent.futures import ProcessPoolExecutor
    C.seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = C.pick_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dec, enc, tok = load(device=dev)
    n_tokens = len(remi_tokenizer())
    assert n_tokens == dec.input_emb.num_embeddings, (n_tokens, dec.input_emb.num_embeddings)
    base = None
    if a.policy_ckpt:
        base = copy.deepcopy(dec)
        dec.load_state_dict(torch.load(a.policy_ckpt, map_location=dev, weights_only=True)["policy_state_dict"])
    prompts = C.load_prompts(a.prompts, a.split)
    if a.n_prompts:
        prompts = prompts[: a.n_prompts]
    per = max(1, a.batch // a.n)                        # captions per batch, a.n pieces each
    records, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for s in range(0, len(prompts), per):
            chunk = [(i, j) for i in range(s, min(s + per, len(prompts))) for j in range(a.n)]
            mem, mm = encode_captions(enc, tok, [q.caption for q in prompts[s:s + per]], dev)
            toks = sample(dec, mem, mm, a.max_len, a.temperature, a.windows, group=a.n)
            scored = list(pool.map(score_tokens, [(x, prompts[i].target) for x, (i, _) in zip(toks.tolist(), chunk)], chunksize=4))
            kl = kl_to_base(dec, base, mem, mm, toks, a.n) if base is not None and a.temperature == 1.0 else None
            for r, ((i, j), x, (midi, sc)) in enumerate(zip(chunk, toks.tolist(), scored)):
                sc["length"] = x.index(EOS) if EOS in x else len(x)
                if kl is not None:
                    sc["kl_to_base"] = kl[r]
                records.append({"prompt": i, "sample": j, "tokens": x, "midi": midi, "scores": sc})
            el = time.time() - t0
            print(f"[t2m] {len(records)}/{len(prompts) * a.n} reward={sum(x['reward'] for _, x in scored) / len(scored):.3f} "
                  f"{el:.0f}s, {el / len(records):.2f}s per piece", flush=True)
    torch.save({"args": vars(a), "prompts": [(q.caption, q.target, q.location) for q in prompts],
                "records": records}, out / "samples.pt")
    by_prompt: List[List[float]] = [[] for _ in prompts]
    for r in records:
        by_prompt[r["prompt"]].append(r["scores"]["reward"])
    summary = {"model": a.policy_ckpt or "text2midi", "windows": a.windows, "split": a.split, "n_prompts": len(prompts),
               "n_per_prompt": a.n, "temperature": a.temperature, "max_len": a.max_len, "seconds": time.time() - t0}
    summary.update(C.summarize([r["scores"] for r in records]))
    summary.update(C.best_of_n(by_prompt))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    C.save_scores(out / "scores.json.gz", prompts, records, vars(a))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
