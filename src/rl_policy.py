"""Policy utilities for RL on the text-conditioned CompoundGPT.

Action factorisation
--------------------
One action = one compound step. The 7 heads are conditionally independent
given the hidden state, and the step type decides which values the other
axes can have (see compound.py docstring): axes that do not apply hold their
sentinel, and axes that apply hold a real value. So the type is drawn first
and the other axes from their heads restricted to what this type allows:

    log pi(step) = log p(type) + sum_a log p_a(value_a | value allowed for type)

Without the restriction a note can come out without a pitch: the pitch head
is trained on all steps, so it gives "no pitch" about the probability that
the next step is not a note. 7% of the notes sampled up to Phase 1 were like
that and were decoded as a very high C sharp. In 1.16 million real notes it
never happens. use_rules("free") brings the old behaviour back.

The sampler feeds the step back as the next input, so rollouts stay on the
training distribution.

Post-processing (truncate to last bar boundary, drop pitch bends, decode) is
a deterministic function of the full trajectory, so it is part of the reward,
not the policy: no step needs to be masked out of the policy gradient.

Sequence layout (identical to generate_conditional_compound.py):
    [prefix_0 .. prefix_{K-1}, BOS, s_0, s_1, ...], positions 0..K+T
logits at position K+t predict s_t.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

from compound import (
    AXIS_SIZES, N_AXES, N_CC_AUX, N_PEDAL_TYPES, SENTINELS, STEP_BAR_END, STEP_BAR_START, STEP_BOS,
    STEP_CC, STEP_CHORD_END, STEP_CHORD_START, STEP_EOS, STEP_NOTE, STEP_PAD,
    STEP_PB, STEP_PEDAL_DOWN, STEP_PEDAL_UP, N_STEP_TYPES,
)
from tokenizer import N_PB_BINS, ROLES

# axis order: step, pitch, dur, vel, pos, voice, aux
_ACTIVE_ROWS = {
    STEP_PAD:         (1, 0, 0, 0, 0, 0, 0),
    STEP_BOS:         (1, 0, 0, 0, 0, 0, 0),
    STEP_EOS:         (1, 0, 0, 0, 0, 0, 0),
    STEP_BAR_START:   (1, 0, 0, 0, 1, 1, 0),
    STEP_BAR_END:     (1, 0, 0, 0, 0, 1, 0),
    STEP_NOTE:        (1, 1, 1, 1, 1, 1, 1),
    STEP_PEDAL_DOWN:  (1, 0, 0, 0, 1, 1, 1),
    STEP_PEDAL_UP:    (1, 0, 0, 0, 1, 1, 1),
    STEP_CC:          (1, 0, 0, 0, 1, 1, 1),
    STEP_PB:          (1, 0, 0, 0, 1, 1, 1),
    STEP_CHORD_START: (1, 0, 0, 0, 1, 1, 0),
    STEP_CHORD_END:   (1, 0, 0, 0, 1, 1, 0),
}
ACTIVE = torch.tensor([_ACTIVE_ROWS[t] for t in range(N_STEP_TYPES)], dtype=torch.bool)
SENT = torch.tensor(SENTINELS, dtype=torch.long)
TERMINAL_TYPES = (STEP_EOS, STEP_PAD)


def _allowed_values(strict: bool) -> torch.Tensor:
    """(step type, axis, value) -> can a step of this type have this value? Axes that do not apply: only the sentinel."""
    ok = torch.zeros(N_STEP_TYPES, N_AXES, max(AXIS_SIZES), dtype=torch.bool)
    for t, active in _ACTIVE_ROWS.items():
        for a, n in enumerate(AXIS_SIZES):
            if a == 0:
                ok[t, a, :n] = True
            elif active[a]:
                ok[t, a, : n - 1 if strict else n] = True
            else:
                ok[t, a, n - 1] = True
    if strict:
        pos, aux = 4, 6
        ok[STEP_BAR_START, pos, 1:] = False                        # a bar starts at position 0
        for t, n in ((STEP_NOTE, len(ROLES)), (STEP_PEDAL_DOWN, N_PEDAL_TYPES), (STEP_PEDAL_UP, N_PEDAL_TYPES),
                     (STEP_CC, N_CC_AUX), (STEP_PB, N_PB_BINS)):   # the aux axis means something else for every type
            ok[t, aux, n:] = False
        ok[STEP_NOTE, aux, SENTINELS[aux]] = True                  # 12% of the real notes have no voice role
    return ok


_RULES = {"strict": _allowed_values(True), "free": _allowed_values(False)}
_rule = "strict"


def use_rules(name: str):
    """"strict" (default), or "free": the sampler of all runs up to Phase 1, for repeating them."""
    global _rule
    assert name in _RULES, name
    _rule = name


def allowed_values(device) -> torch.Tensor:
    return _RULES[_rule].to(device)


def impossible(steps: torch.Tensor) -> torch.Tensor:
    """(..., N_AXES) -> (...,) bool: steps that the current rules cannot produce, like a note without a pitch."""
    ok = allowed_values(steps.device)[steps[..., 0]]               # (..., N_AXES, values)
    return ~ok.gather(-1, steps.unsqueeze(-1)).squeeze(-1).all(-1)


def active_mask(step_types: torch.Tensor) -> torch.Tensor:
    """(...,) step-type ids -> (..., N_AXES) bool mask of axes that apply."""
    return ACTIVE.to(step_types.device)[step_types]


def canonicalize(steps: torch.Tensor) -> torch.Tensor:
    """Set non-applicable axes to their sentinels. steps: (..., N_AXES)."""
    m = active_mask(steps[..., 0])
    return torch.where(m, steps, SENT.to(steps.device).expand_as(steps))


# --- Model plumbing ------------------------------------------------------------

def step_embeds(gpt, steps: torch.Tensor) -> torch.Tensor:
    """(B, T, N_AXES) -> (B, T, d_model), same as the model's own input path."""
    x = gpt.input_embeds[0](steps[..., 0])
    for a in range(1, gpt.n_axes):
        x = x + gpt.input_embeds[a](steps[..., a])
    return x


class StepDecoder:
    """KV-cached decoding, one step at a time. Same function as forward_full, built for speed:
    the cache is allocated once, and the 7 embedding tables and the 7 heads are one matrix each."""

    def __init__(self, gpt, batch: int, max_len: int):
        cfg, w = gpt.config, gpt.heads[0].weight
        self.gpt, self.len = gpt, 0
        self.cache = [torch.empty(2, batch, cfg.n_heads, max_len, cfg.d_model // cfg.n_heads, device=w.device, dtype=w.dtype)
                      for _ in gpt.blocks]
        self.emb = torch.cat([e.weight for e in gpt.input_embeds])          # (sum of axis sizes, d)
        self.head = torch.cat([h.weight for h in gpt.heads])
        sizes = torch.tensor(cfg.axis_sizes, device=w.device)
        self.offset = sizes.cumsum(0) - sizes
        # (axis, value) -> column of the joint logits. Values an axis does not have point at an extra -inf column.
        v = torch.arange(int(sizes.max()), device=w.device)
        self.column = torch.where(v < sizes[:, None], self.offset[:, None] + v, sizes.sum())

    def embed(self, step: torch.Tensor) -> torch.Tensor:
        """(B, N_AXES) -> (B, 1, d), same as step_embeds."""
        return self.emb[step + self.offset].sum(1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Append embeddings x (B, T, d); returns logits (B, N_AXES, largest axis) for the next step."""
        B, T, C = x.shape
        s, e = self.len, self.len + T
        assert s == 0 or T == 1, "only the first call may hold several positions"
        self.len = e
        h = x + self.gpt.wpe.weight[s:e]
        for block, kv in zip(self.gpt.blocks, self.cache):
            a = block.attn
            q, k, v = a.qkv(block.ln1(h)).view(B, T, 3, a.n_heads, a.head_dim).permute(2, 0, 3, 1, 4)
            kv[0, :, :, s:e] = k
            kv[1, :, :, s:e] = v
            out = F.scaled_dot_product_attention(q, kv[0, :, :, :e], kv[1, :, :, :e], is_causal=T > 1)
            h = h + a.proj(out.transpose(1, 2).reshape(B, T, C))
            h = h + block.mlp(block.ln2(h))
        flat = self.gpt.ln_f(h[:, -1]) @ self.head.T
        return F.pad(flat, (0, 1), value=float("-inf"))[:, self.column].float()


def draw(logprobs: torch.Tensor) -> torch.Tensor:
    """One exact draw per row of (..., V) log-probabilities (Gumbel-max).
    torch.multinomial would do, but it makes the CPU wait for the GPU twice per call."""
    q = torch.empty_like(logprobs).exponential_().clamp_min_(6e-8)
    return (logprobs - q.log()).argmax(-1)


def forward_full(gpt, x: torch.Tensor) -> List[torch.Tensor]:
    pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
    return gpt(inputs_embeds=x, position_ids=pos)


def bos_steps(B: int, device) -> torch.Tensor:
    s = SENT.clone()
    s[0] = STEP_BOS
    return s.to(device).view(1, 1, N_AXES).expand(B, 1, N_AXES)


def _process_logits(l: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Batched temperature / top-k / top-p on (B, V) logits."""
    l = l / temperature
    if top_k > 0 and top_k < l.size(-1):
        kth = torch.topk(l, top_k, dim=-1).values[..., -1:]
        l = l.masked_fill(l < kth, float("-inf"))
    if top_p < 1.0:
        sl, si = torch.sort(l, descending=True, dim=-1)
        cp = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
        remove = cp > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sl = sl.masked_fill(remove, float("-inf"))
        l = torch.full_like(l, float("-inf")).scatter(-1, si, sl)
    return l


@dataclass
class Rollout:
    steps: torch.Tensor      # (B, T, N_AXES) canonical steps (BOS excluded)
    mask: torch.Tensor       # (B, T) True for real actions (incl. the terminal EOS)
    logp: torch.Tensor       # (B, T) log-prob of each action under the SAMPLING distribution

    @property
    def lengths(self) -> torch.Tensor:
        return self.mask.sum(-1)

    def step_lists(self) -> List[List[List[int]]]:
        out = []
        for b in range(self.steps.size(0)):
            n = int(self.mask[b].sum())
            out.append(self.steps[b, :n].tolist())
        return out


@torch.no_grad()
def sample(gpt, prefix: torch.Tensor, max_steps: int, temperature: float = 1.0,
           top_k: int = 0, top_p: float = 1.0) -> Rollout:
    """Batched KV-cached sampling. prefix: (B, K, d_model) soft prompt embeddings.

    With temperature=1, top_k=0, top_p=1 the recorded logp is exactly the
    policy's log-prob (needed for importance ratios in GRPO).
    """
    B, K, _ = prefix.shape
    device = prefix.device
    max_steps = min(max_steps, gpt.config.block_size - K - 1)
    dec = StepDecoder(gpt, B, K + 1 + max_steps)
    allowed = allowed_values(device)
    pad_step = SENT.to(device).clone()
    pad_step[0] = STEP_PAD
    done = torch.zeros(B, dtype=torch.bool, device=device)
    all_steps, all_mask, all_logp = [], [], []
    x = torch.cat([prefix, step_embeds(gpt, bos_steps(B, device))], dim=1)
    for t in range(max_steps):
        logits = dec.forward(x)                                                                     # (B, N_AXES, V)
        kind_lp = F.log_softmax(_process_logits(logits[:, :1], temperature, top_k, top_p), dim=-1)
        kind = draw(kind_lp)                                                                        # (B, 1): the step type
        rest = logits[:, 1:].masked_fill(~allowed[kind[:, 0], 1:], float("-inf"))
        rest_lp = F.log_softmax(_process_logits(rest, temperature, top_k, top_p), dim=-1)
        values = draw(rest_lp)
        lp = kind_lp.gather(-1, kind.unsqueeze(-1)).squeeze(-1).sum(-1) + rest_lp.gather(-1, values.unsqueeze(-1)).squeeze(-1).sum(-1)
        alive = ~done
        step = torch.where(alive.unsqueeze(-1), torch.cat([kind, values], 1), pad_step)
        all_steps.append(step)
        all_mask.append(alive)
        all_logp.append(lp * alive)
        done = done | (step[:, 0] == STEP_EOS) | (step[:, 0] == STEP_PAD)
        if t % 16 == 15 and bool(done.all()):                # asking the GPU every step would slow it down
            break
        if t + 1 < max_steps:
            x = dec.embed(step)
    mask = torch.stack(all_mask, 1)
    T = int(mask.any(0).sum())                               # drop the steps after the last piece ended
    return Rollout(torch.stack(all_steps, 1)[:, :T], mask[:, :T], torch.stack(all_logp, 1)[:, :T])


def sequence_logprob(gpt, prefix: torch.Tensor, steps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Teacher-forced per-step log-prob of canonical steps. Differentiable.

    prefix: (B, K, d); steps: (B, T, N_AXES); mask: (B, T). Returns (B, T),
    zero where mask is False.
    """
    B, T, _ = steps.shape
    K = prefix.size(1)
    inp = torch.cat([bos_steps(B, steps.device), steps[:, :-1]], dim=1)
    x = torch.cat([prefix, step_embeds(gpt, inp)], dim=1)
    logits = forward_full(gpt, x)
    act, allowed = active_mask(steps[..., 0]), allowed_values(steps.device)
    total = torch.zeros(B, T, device=steps.device)
    for a in range(N_AXES):
        l = logits[a][:, K:K + T, :].float()
        if a > 0:
            l = l.masked_fill(~allowed[steps[..., 0], a, : l.size(-1)], float("-inf"))
        lp = F.log_softmax(l, dim=-1)
        total = total + lp.gather(-1, steps[..., a:a + 1]).squeeze(-1) * act[..., a]
    return total * mask


# --- Loading -------------------------------------------------------------------

@dataclass
class Components:
    clap: torch.nn.Module            # frozen; owns the ORIGINAL gpt (do not train it)
    projector: torch.nn.Module       # frozen prefix projector
    base_gpt: torch.nn.Module        # the gpt as loaded (shared with clap)

    @torch.no_grad()
    def text_emb(self, captions: List[str], device) -> torch.Tensor:
        from prefix_projector import clap_text_for_prefix_projector
        return clap_text_for_prefix_projector(self.clap, captions, device=device)

    @torch.no_grad()
    def prefix(self, captions: List[str], device) -> torch.Tensor:
        return self.projector(self.text_emb(captions, device))

    def fresh_policy(self) -> torch.nn.Module:
        """Independent copy of the generator for training / as frozen reference."""
        g = copy.deepcopy(self.base_gpt)
        for p in g.parameters():
            p.requires_grad_(True)
        return g


def load_components(gpt_ckpt: str, clap_ckpt: str, prefix_ckpt: str, device,
                    n_prefix_tokens: int = 8) -> Components:
    """Reproduce the Phase-3 load exactly (as generate_conditional_compound.py)."""
    from prefix_projector import load_phase3_compound_components
    clap, gpt, projector, _ = load_phase3_compound_components(
        compound_midi_checkpoint=gpt_ckpt, compound_clap_checkpoint=clap_ckpt,
        n_prefix_tokens=n_prefix_tokens, device=device)
    ck = torch.load(Path(prefix_ckpt), map_location=device, weights_only=True)
    state = None
    if isinstance(ck, dict):
        state = ck.get("projector_state_dict") or ck.get("model_state_dict") or ck.get("model")
    missing, unexpected = projector.load_state_dict(state if state is not None else ck, strict=False)
    if missing:
        raise RuntimeError(f"prefix projector checkpoint missing keys: {missing}")
    for m in (clap, gpt, projector):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return Components(clap, projector, gpt)


def load_policy_state(gpt, path: str, device, projector=None) -> bool:
    """Load an RL checkpoint into gpt. If the checkpoint carries a trained prefix
    projector and `projector` is given, load that too (in place).
    Returns True when a trained projector was loaded."""
    ck = torch.load(path, map_location=device, weights_only=True)
    gpt.load_state_dict(ck["policy_state_dict"] if "policy_state_dict" in ck else ck)
    if projector is not None and isinstance(ck, dict) and "prefix_state_dict" in ck:
        projector.load_state_dict(ck["prefix_state_dict"])
        return True
    return False
