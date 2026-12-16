"""Compare src/text2midi.py with the authors' own code and weights, and measure the window mismatch.

  python src/check_text2midi.py --midi-root data/midicaps      # needs ext/text2midi, ext/flan_t5_base, ext/site

1. Logits: the authors' Transformer.forward against ours, for the released windows (n = length) and for
   the trained ones (their code on a sequence padded to 2047). Ours must match both, cached and not.
2. Loss on real music: how well does each mode predict the next token of real MidiCaps test pieces?
   The mode that matches training should win.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

import rl_common as C
import text2midi as T


def authors_model(path="ext/text2midi/transformer_model.py", ckpt="ext/text2midi/pytorch_model.bin", t5="ext/flan_t5_base"):
    """Their Transformer class. Imports it does not need here (mixture of experts, file readers) are stubbed."""
    for name, attrs in (("jsonlines", ()), ("st_moe_pytorch", ("MoE", "SparseMoEBlock")), ("einops", ("rearrange",))):
        if importlib.util.find_spec(name) is None:
            m = types.ModuleType(name)
            for x in attrs:
                setattr(m, x, None)
            sys.modules[name] = m
    import transformers
    real = transformers.T5EncoderModel
    build = staticmethod(lambda *_a, **_k: real(transformers.T5Config.from_pretrained(t5)))
    transformers.T5EncoderModel = type("T5FromConfig", (), {"from_pretrained": build})    # weights come from ckpt
    try:
        spec = importlib.util.spec_from_file_location("t2m_released", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.Transformer(524, 768, 8, 2048, 18, 1024, False, 8, device="cpu")
    finally:
        transformers.T5EncoderModel = real
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    p.add_argument("--midi-root", type=Path, default=Path("data/midicaps"))
    p.add_argument("--pieces", type=int, default=32)
    p.add_argument("--out", default="runs/text2midi_check.json")
    a = p.parse_args()
    torch.manual_seed(0)
    dec, enc, tok = T.load()
    remi = T.remi_tokenizer()
    prompts = C.load_prompts(a.prompts, "dev")

    pieces = []
    for q in prompts:                                   # dev captions: nothing here touches the test split
        f = a.midi_root / q.location
        if not f.exists():
            continue
        try:
            ids = [T.BOS] + remi(str(f)).ids + [T.EOS]
        except Exception:
            continue
        if len(ids) >= 2048:
            pieces.append((q.caption, ids[:2048]))
        if len(pieces) == a.pieces:
            break
    print(f"{len(pieces)} real pieces of at least 2048 tokens", flush=True)

    ref = authors_model()
    out = {}
    cap, ids = pieces[0]
    b = tok([cap], return_tensors="pt", truncation=True)
    mem, mm = T.encode_captions(enc, tok, [cap], "cpu")
    for n in (1, 80, 333, 1000):
        x = torch.tensor([ids[:n]])
        theirs = ref(b.input_ids, b.attention_mask, x)
        ours = dec(x, mem, mm, windows="released")
        out[f"released_n{n}_max_logit_difference"] = float((theirs - ours).abs().max())
    padded = torch.tensor([ids[:600] + [T.PAD] * (2047 - 600)])
    theirs = ref(b.input_ids, b.attention_mask, padded)[:, :600]
    ours = dec(padded[:, :600], mem, mm, windows="trained")
    cache = T.CachedDecoder(dec, mem, mm)
    stepped = torch.stack([cache.step(padded[:, t]) for t in range(600)], 1)
    out["trained_max_logit_difference"] = float((theirs - ours).abs().max())
    out["trained_cached_max_logit_difference"] = float((theirs - stepped).abs().max())
    out["logit_scale"] = float(theirs.abs().max())
    print(json.dumps(out, indent=2), flush=True)

    # Next-token loss on real pieces at several positions, averaged over the 16 tokens after each position
    pos = (16, 48, 96, 192, 384, 768, 1536, 2000)
    loss = {m: {t: [] for t in pos} for m in ("trained", "released")}
    for cap, ids in pieces:
        mem, mm = T.encode_captions(enc, tok, [cap], "cpu")
        x = torch.tensor([ids])
        lp = F.log_softmax(dec(x[:, :2047], mem, mm, windows="trained"), -1)[0]
        for t in pos:
            for s in range(t, t + 16, 4):               # every 4th, the released mode needs one full pass each
                loss["trained"][t].append(-float(lp[s, ids[s + 1]]))
                r = F.log_softmax(dec(x[:, :s + 1], mem, mm, windows="released")[0, -1], -1)
                loss["released"][t].append(-float(r[ids[s + 1]]))
    out["next_token_loss"] = {m: {t: round(sum(v) / len(v), 4) for t, v in d.items()} for m, d in loss.items()}
    out["next_token_loss_mean"] = {m: round(sum(sum(v) for v in d.values()) / sum(len(v) for v in d.values()), 4)
                                   for m, d in loss.items()}
    print(json.dumps(out, indent=2))
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
