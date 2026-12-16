"""Baseline: sample from the public Text2midi checkpoint (amaai-lab/text2midi, AAAI 2025).

  python src/text2midi.py --split test --n 4 --windows trained  --out runs/t2m_trained
  python src/text2midi.py --split test --n 1 --windows released --out runs/t2m_released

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
    """Token-by-token decoding with the windows the model was trained with.

    A window never looks back past its own start, so the cache holds at most one window
    (2047 pieces) plus the pieces of the token that crosses into the next one.
    """

    def __init__(self, model: Text2MidiDecoder, memory, mem_mask=None):
        self.m, self.H, self.N = model, model.heads, model.n_train
        B, dh = memory.size(0), model.d // model.heads
        L = len(model.decoder.layers)
        self.K = memory.new_zeros(L, B, 1, self.N + 2 * self.H, dh)
        self.V = torch.zeros_like(self.K)
        self.mem = [layer.memory_kv(memory) for layer in model.decoder.layers]
        self.mm = model.mask4(mem_mask)
        self.base = 0                                   # index of the piece in cache slot 0
        self.t = 0

    def step(self, tok):
        """tok: (B,) token at position t. Returns (B, V) logits for position t + 1."""
        m, H, N = self.m, self.H, self.N
        p0 = H * self.t                                 # this token's pieces are p0 .. p0 + H - 1
        start = p0 // N * N                             # start of the window its first piece is in
        if start > self.base:                           # a new window began: drop the old one
            src, cnt = start - self.base, p0 - start
            if cnt:
                self.K[..., :cnt, :] = self.K[..., src:src + cnt, :].clone()
                self.V[..., :cnt, :] = self.V[..., src:src + cnt, :].clone()
            self.base = start
        lo, hi = p0 - self.base, p0 - self.base + H
        p = torch.arange(p0, p0 + H, device=tok.device)[:, None]
        c = torch.arange(self.base, p0 + H, device=tok.device)[None]
        mask = (c <= p) & (c >= p // N * N)
        x = m.embed(tok)[:, None]
        B = x.size(0)
        for i, layer in enumerate(m.decoder.layers):
            q, k, v = (y.view(B, 1, H, -1) for y in layer.self_attn.to_qkv(x).chunk(3, dim=-1))
            self.K[i, :, :, lo:hi], self.V[i, :, :, lo:hi] = k, v
            sa = F.scaled_dot_product_attention(q, self.K[i, :, :, :hi], self.V[i, :, :, :hi], attn_mask=mask)
            x = layer.after_self_attention(x, sa.reshape(B, 1, -1), self.mem[i], self.mm)
        self.t += 1
        return m.projection(m.decoder.norm(x))[:, 0]


def _draw(logits, temperature):
    return torch.multinomial(F.softmax(logits.float() / temperature, dim=-1), 1).squeeze(-1)


@torch.no_grad()
def sample(model: Text2MidiDecoder, memory, mem_mask, max_len=2000, temperature=1.0, windows="trained"):
    """(B, max_len) tokens, BOS excluded. Never stops early, like the authors' generate()."""
    tok = torch.full((memory.size(0),), BOS, dtype=torch.long, device=memory.device)
    out = []
    if windows == "trained":
        dec = CachedDecoder(model, memory, mem_mask)
        for _ in range(max_len):
            tok = _draw(dec.step(tok), temperature)
            out.append(tok)
        return torch.stack(out, 1)
    seq = tok[:, None]
    mm = model.mask4(mem_mask)
    mem = [layer.memory_kv(memory) for layer in model.decoder.layers]
    for _ in range(max_len):
        x = model.embed(seq)
        for layer, kv in zip(model.decoder.layers, mem):
            q, k, v = layer.self_attn.to_qkv(x).chunk(3, dim=-1)
            x = layer.after_self_attention(x, windowed_attention(q, k, v, model.heads, seq.size(1)), kv, mm)
        tok = _draw(model.projection(model.decoder.norm(x[:, -1])), temperature)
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
    remi = remi_tokenizer()
    assert len(remi) == dec.input_emb.num_embeddings, (len(remi), dec.input_emb.num_embeddings)
    prompts = C.load_prompts(a.prompts, a.split)
    if a.n_prompts:
        prompts = prompts[: a.n_prompts]
    jobs = [(i, j) for i in range(len(prompts)) for j in range(a.n)]
    records, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for s in range(0, len(jobs), a.batch):
            chunk = jobs[s:s + a.batch]
            mem, mm = encode_captions(enc, tok, [prompts[i].caption for i, _ in chunk], dev)
            toks = sample(dec, mem, mm, a.max_len, a.temperature, a.windows).tolist()
            midis = [tokens_to_midi(remi, x) for x in toks]
            scores = list(pool.map(score_midi, [(m, prompts[i].target) for m, (i, _) in zip(midis, chunk)], chunksize=4))
            for (i, j), x, m, sc in zip(chunk, toks, midis, scores):
                sc["length"] = x.index(EOS) if EOS in x else len(x)
                records.append({"prompt": i, "sample": j, "tokens": x, "midi": m, "scores": sc})
            el = time.time() - t0
            print(f"[t2m] {len(records)}/{len(jobs)} reward={sum(x['reward'] for x in scores) / len(scores):.3f} "
                  f"{el:.0f}s, {el / len(records):.2f}s per piece", flush=True)
    torch.save({"args": vars(a), "prompts": [(q.caption, q.target, q.location) for q in prompts],
                "records": records}, out / "samples.pt")
    by_prompt: List[List[float]] = [[] for _ in prompts]
    for r in records:
        by_prompt[r["prompt"]].append(r["scores"]["reward"])
    summary = {"model": "text2midi", "windows": a.windows, "split": a.split, "n_prompts": len(prompts),
               "n_per_prompt": a.n, "temperature": a.temperature, "max_len": a.max_len, "seconds": time.time() - t0}
    summary.update(C.summarize([r["scores"] for r in records]))
    summary.update(C.best_of_n(by_prompt))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    C.save_scores(out / "scores.json.gz", prompts, records, vars(a))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
