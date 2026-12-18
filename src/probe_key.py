"""Can the caption's key, and its instruments, still be read at each stage on its way into our model?

  python src/probe_key.py --out runs/probe_key.json                                   # CPU, about 10 minutes

A caption becomes a sentence embedding, then one 256-number CLAP vector, then 8 conditioning tokens for the GPT. For each
stage a small classifier learns to name the key (24 classes) from training captions and is tested on other captions. What
it cannot read there, the policy cannot know either, however long it is trained. A second classifier names the instrument
families (17 yes/no answers); its F1 against the caption's families is scored like the reward scores a piece.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_common as C  # noqa: E402


def fit_probe(x: torch.Tensor, y: torch.Tensor, n_classes: int, hidden: int = 0, epochs: int = 30, lr: float = 2e-3,
              batch: int = 256, weight_decay: float = 1e-4, seed: int = 0):
    """Softmax regression (hidden = 0) or one hidden layer. Returns features -> predicted class."""
    torch.manual_seed(seed)
    mean, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    d = x.size(1)
    net = torch.nn.Linear(d, n_classes) if not hidden else torch.nn.Sequential(
        torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(hidden, n_classes))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    z = (x - mean) / sd
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            if len(i) < batch and len(x) >= batch:
                continue
            loss = F.cross_entropy(net(z[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return lambda q: net((q - mean) / sd).argmax(1)


def fit_set_probe(x: torch.Tensor, y: torch.Tensor, hidden: int = 0, epochs: int = 30, lr: float = 2e-3, batch: int = 256,
                  weight_decay: float = 1e-4, seed: int = 0):
    """One yes/no answer per column of y (0/1). Returns features -> predicted 0/1 matrix."""
    torch.manual_seed(seed)
    mean, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    d, n = x.size(1), y.size(1)
    net = torch.nn.Linear(d, n) if not hidden else torch.nn.Sequential(
        torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(hidden, n))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs * (len(x) // batch), 1))
    z = (x - mean) / sd
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            if len(i) < batch and len(x) >= batch:
                continue
            loss = F.binary_cross_entropy_with_logits(net(z[i]), y[i].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return lambda q: (net((q - mean) / sd) > 0).long()


def set_scores(pred: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    """F1 of the predicted set against the true set, averaged over captions as the reward does for pieces."""
    hit = (pred * y).sum(1).float()
    prec, rec = hit / pred.sum(1).clamp(min=1), hit / y.sum(1).clamp(min=1)
    f1 = torch.where(hit > 0, 2 * prec * rec / (prec + rec).clamp(min=1e-9), torch.zeros_like(hit))
    return {"F1": float(f1.mean()), "precision": float(prec.mean()), "recall": float(rec.mean()),
            "whole set right": float((pred == y).all(1).float().mean())}


def key_accuracy(pred: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    """Classes are tonic + 12 * minor."""
    ok, minor = (pred == y).float(), y >= 12
    return {"exact": float(ok.mean()), "major": float(ok[~minor].mean()), "minor": float(ok[minor].mean()),
            "tonic": float((pred % 12 == y % 12).float().mean()), "mode": float(((pred >= 12) == minor).float().mean()),
            "every key alike": float(torch.stack([ok[y == k].mean() for k in y.unique()]).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    p.add_argument("--n-train", type=int, default=30000)
    p.add_argument("--n-test", type=int, default=5000, help="other training captions, never the test split")
    p.add_argument("--policy-ckpt", help="also probe the projector trained in this RL run")
    p.add_argument("--out", default="runs/probe_key.json")
    a = p.parse_args()
    import rl_policy as P
    dev = C.pick_device()
    comp = P.load_components("hf_ckpt/checkpoints/compound_best.pt", "hf_ckpt/checkpoints/clap_compound_best.pt",
                             "hf_ckpt/checkpoints/prefix_projector_best.pt", dev)
    rows = random.Random(0).sample(C.load_prompts(a.prompts, "train"), a.n_train + a.n_test)
    parts = {"train": rows[: a.n_train], "other": rows[a.n_train:], "dev": C.load_prompts(a.prompts, "dev")}

    @torch.no_grad()
    def stages(prompts):
        out = {"sentence embedding": [], "CLAP vector": [], "conditioning tokens": []}
        for s in range(0, len(prompts), 512):
            caps = [q.caption for q in prompts[s:s + 512]]
            emb = comp.text_emb(caps, dev)
            out["sentence embedding"].append(comp.clap.encode_text(caps, dev).float().cpu())
            out["CLAP vector"].append(emb.float().cpu())
            out["conditioning tokens"].append(comp.projector(emb).flatten(1).float().cpu())
        return {k: torch.cat(v) for k, v in out.items()}

    X = {k: stages(v) for k, v in parts.items()}
    Y = {k: torch.tensor([q.target.tonic + 12 * int(q.target.minor) for q in v]) for k, v in parts.items()}
    res = {"share of minor keys": float((Y["other"] >= 12).float().mean())}
    for name in X["train"]:
        for label, hidden in (("linear", 0), ("one hidden layer", 1024)):
            predict = fit_probe(X["train"][name], Y["train"], 24, hidden)
            with torch.no_grad():
                res[f"{name}, {label}"] = {k: key_accuracy(predict(X[k][name]), Y[k]) for k in ("other", "dev")}
            print(f"{name:20s} ({X['train'][name].size(1)} numbers) {label:16s} "
                  + "  ".join(f"{k} {100 * v:.1f}" for k, v in res[f"{name}, {label}"]["other"].items()), flush=True)
    import rewards as R
    n_fam = R.DRUMS + 1
    S = {k: torch.tensor([[int(f in q.target.families) for f in range(n_fam)] for q in v]) for k, v in parts.items()}
    for name in X["train"]:
        for label, hidden in (("linear", 0), ("one hidden layer", 1024)):
            predict = fit_set_probe(X["train"][name], S["train"], hidden)
            with torch.no_grad():
                res[f"instruments: {name}, {label}"] = {k: set_scores(predict(X[k][name]), S[k]) for k in ("other", "dev")}
                missed = 1 - (predict(X["other"][name]) * S["other"]).sum(0) / S["other"].sum(0).clamp(min=1)
            res[f"instruments: {name}, {label}"]["missed, by family"] = {R.FAMILY_NAMES[f]: float(missed[f]) for f in range(n_fam)}
            print(f"instruments: {name:20s} {label:16s} "
                  + "  ".join(f"{k} {100 * v:.1f}" for k, v in res[f"instruments: {name}, {label}"]["other"].items()), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
