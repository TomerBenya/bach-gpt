"""Shared plumbing for the RL scripts: prompts, batched rewards, metrics, logging."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

import rewards as R


# --- Prompts -------------------------------------------------------------------

@dataclass(frozen=True)
class Prompt:
    caption: str
    target: R.Target
    location: str = ""


def _iter_midicaps_rows(source: str) -> Iterable[Dict]:
    """Rows from a local .json/.jsonl/.parquet/.csv, or the HF dataset id."""
    p = Path(source)
    if p.exists():
        if p.suffix in (".jsonl", ".json"):
            # MidiCaps ships train.json as JSON Lines; accept a JSON array too.
            with open(p) as f:
                head = f.read(1)
                f.seek(0)
                if head == "[":
                    yield from json.load(f)
                else:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)
        elif p.suffix == ".parquet":
            import pandas as pd
            yield from pd.read_parquet(p).to_dict("records")
        elif p.suffix == ".csv":
            import pandas as pd
            yield from pd.read_csv(p).to_dict("records")
        else:
            raise ValueError(f"unsupported prompt file: {p}")
    else:
        from datasets import load_dataset
        for row in load_dataset(source, split="train"):
            yield row


def _listify(v):
    if v is None:
        return []
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return [v]
    return list(v)


_PROMPT_CACHE: Dict[str, tuple] = {}
SPLITS_DIR = Path(__file__).resolve().parents[1] / "splits"


def usable_prompts(source: str = "amaai-lab/MidiCaps") -> tuple:
    """(non-test rows, official-test rows) with a parseable key and >=1 named instrument."""
    if source not in _PROMPT_CACHE:                # parse the file once per process
        usable_train, usable_test = [], []
        for row in _iter_midicaps_rows(source):
            row = dict(row)
            row["instrument_summary"] = _listify(row.get("instrument_summary"))
            row["instrument_numbers_sorted"] = _listify(row.get("instrument_numbers_sorted"))
            t = R.target_from_row(row)
            if t.tonic is None or not t.families or not row.get("caption"):
                continue
            pr = Prompt(str(row["caption"]).strip(), t, str(row.get("location", "")))
            is_test = str(row.get("test_set", "")).lower() in ("true", "1")
            (usable_test if is_test else usable_train).append(pr)
        _PROMPT_CACHE[source] = (tuple(usable_train), tuple(usable_test))
    return _PROMPT_CACHE[source]


def caption_key(caption: str) -> str:
    """Case- and whitespace-insensitive caption text, for finding duplicates."""
    return " ".join(caption.lower().split())


def load_prompts(source: str = "amaai-lab/MidiCaps", split: str = "train",
                 splits_dir: Optional[Path] = None) -> List[Prompt]:
    """MidiCaps prompts with a verifiable target, by frozen split (see make_splits.py).

    test  : splits/test.txt, held-out captions; final numbers only ("eval" is an alias)
    dev   : splits/dev.txt, 256 captions for every tuning decision
    train : all other rows, minus official MidiCaps test rows and minus any row whose
            caption text also appears in dev or test
    """
    d = Path(splits_dir) if splits_dir else SPLITS_DIR
    if split == "eval":
        split = "test"
    if split not in ("test", "dev", "train"):
        raise ValueError(split)
    held = {}
    for name in ("test", "dev"):
        f = d / f"{name}.txt"
        if not f.exists():
            raise FileNotFoundError(f"{f} is missing; it is committed to the repo and built by src/make_splits.py")
        held[name] = f.read_text().split()
    if (d / "PROVISIONAL").exists() and split != "train":
        print(f"[splits] WARNING: {split} is PROVISIONAL, base-model training files are not removed yet "
              f"(see {d / 'PROVISIONAL'})", flush=True)
    usable_train, usable_test = usable_prompts(source)
    if split == "train":
        locs = set(held["test"]) | set(held["dev"])
        texts = {caption_key(p.caption) for p in usable_train + usable_test if p.location in locs}
        return [p for p in usable_train if p.location not in locs and caption_key(p.caption) not in texts]
    by_loc = {p.location: p for p in usable_train + usable_test}
    missing = [l for l in held[split] if l not in by_loc]
    if missing:
        raise ValueError(f"{len(missing)} {split} files are not in {source}, e.g. {missing[0]}")
    return [by_loc[l] for l in held[split]]


def keep_train_prompts(data: Dict, source: str) -> Dict:
    """Drop the records of saved samples whose caption is not in the current train split.

    Sample files made before the splits were frozen also contain official test rows and
    captions that are now in dev; training on those would leak."""
    ok = {p.location for p in load_prompts(source, "train")}
    bad = {i for i, pr in enumerate(data["prompts"]) if pr[2] not in ok}
    kept = [r for r in data["records"] if r["prompt"] not in bad]
    print(f"[data] {len(data['prompts']) - len(bad)} of {len(data['prompts'])} captions are in the train split; "
          f"{len(kept)} of {len(data['records'])} samples kept", flush=True)
    return dict(data, records=kept)


# --- Rewards -------------------------------------------------------------------

def _score_one(args):
    steps, target = args
    return R.reward_from_steps(steps, target).as_dict()


class RewardPool:
    """Scores rollouts in parallel worker processes (decode + analysis is CPU work)."""

    def __init__(self, workers: int = 0):
        self.workers = workers or max(1, min(16, (os.cpu_count() or 2) - 1))
        self.pool = ProcessPoolExecutor(self.workers) if self.workers > 1 else None

    def __call__(self, step_lists: Sequence, targets: Sequence[R.Target]) -> List[Dict[str, float]]:
        jobs = list(zip(step_lists, targets))
        if self.pool is None:
            return [_score_one(j) for j in jobs]
        return list(self.pool.map(_score_one, jobs, chunksize=max(1, len(jobs) // (4 * self.workers))))

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


REWARD_MODES = ("full", "no_gate", "key_only", "inst_only", "exact_key")


def combine(scores: Dict[str, float], mode: str = "full") -> float:
    """Scalar training reward from the score components.

    full      : validity * (0.5 key + 0.5 instruments)   (the main setting)
    no_gate   : 0.5 key + 0.5 instruments                 (reward-hacking ablation)
    key_only  : validity * key
    inst_only : validity * instruments
    exact_key : full without the half credit for the relative key and for the right tonic in the wrong mode
    """
    k, i, v = scores["key"], scores["instruments"], scores["valid"]
    if mode == "exact_key":
        return v * (R.W_KEY * scores["key_exact"] + R.W_INST * i)
    if mode == "full":
        return v * (R.W_KEY * k + R.W_INST * i)
    if mode == "no_gate":
        return R.W_KEY * k + R.W_INST * i
    if mode == "key_only":
        return v * k
    if mode == "inst_only":
        return v * i
    raise ValueError(mode)


def summarize(records: List[Dict[str, float]], prefix: str = "") -> Dict[str, float]:
    if not records:
        return {}
    keys = records[0].keys()
    return {f"{prefix}{k}": float(np.mean([r[k] for r in records])) for k in keys}


def best_of_n(rewards_per_prompt: List[List[float]], ns=(1, 2, 4, 8, 16)) -> Dict[str, float]:
    """Unbiased expected max of n draws (without replacement) from k samples per prompt."""
    out = {}
    for n in ns:
        vals = []
        for rs in rewards_per_prompt:
            k = len(rs)
            if k < n:
                continue
            s = sorted(rs)
            # P(i-th smallest is the max of a random n-subset) = C(i, n-1) / C(k, n)
            denom = math.comb(k, n)
            vals.append(sum(s[i] * math.comb(i, n - 1) for i in range(n - 1, k)) / denom)
        if vals:
            out[f"best_of_{n}"] = float(np.mean(vals))
    return out


class CaptionSampler:
    """Training captions for one iteration. hard = 0: all captions are equally likely. hard > 0: captions in keys that the
    policy misses more often come more often, with the weight (share of misses) ** hard, and at least 5% of the top weight."""

    def __init__(self, prompts: Sequence[Prompt], hard: float = 0.0, memory: float = 0.98):
        self.prompts, self.hard, self.memory = prompts, hard, memory
        by = {}
        for p in prompts:
            by.setdefault((p.target.tonic, p.target.minor), []).append(p)
        self.keys = sorted(by)
        self.captions = [by[k] for k in self.keys]
        self.right = [0.0] * len(self.keys)            # running share of pieces in the right key, one number per key

    def weights(self) -> List[float]:
        miss = [1 - r for r in self.right]
        return [max(m / max(max(miss), 1e-9), 0.05) ** self.hard for m in miss]

    def draw(self, n: int) -> List[Prompt]:
        if not self.hard:
            return random.sample(self.prompts, n)
        w = [len(c) * x for c, x in zip(self.captions, self.weights())]
        return [random.choice(c) for c in random.choices(self.captions, w, k=n)]

    def update(self, prompts: Sequence[Prompt], key_exact: Sequence[float]):
        """key_exact: for each caption, the share of its pieces in the right key."""
        for p, x in zip(prompts, key_exact):
            i = self.keys.index((p.target.tonic, p.target.minor))
            self.right[i] += (1 - self.memory) * (x - self.right[i])


def key_by_mode(scores: Sequence[Dict], targets: Sequence[R.Target], prefix: str = "") -> Dict[str, float]:
    """Share of pieces in the right key, for captions in major and in minor keys."""
    out = {}
    for name, minor in (("major", False), ("minor", True)):
        x = [s["key_exact"] for s, t in zip(scores, targets) if t.minor == minor]
        out[f"{prefix}key_{name}"] = sum(x) / max(len(x), 1)
    return out


def dev_scores(policy, prefix_of, prompts: Sequence[Prompt], pool, max_steps: int, n: int = 4, at_once: int = 64) -> Dict[str, float]:
    """Evaluation during training: n samples per caption, `at_once` captions at a time so that it fits next to other runs."""
    import rl_policy as P
    scores, targets, lengths = [], [], []
    for s in range(0, len(prompts), at_once):
        part = [q for q in prompts[s:s + at_once] for _ in range(n)]
        with torch.no_grad():
            ro = P.sample(policy, prefix_of([q.caption for q in part]), max_steps)
        targets += [q.target for q in part]
        scores += pool(ro.step_lists(), [q.target for q in part])
        lengths += ro.lengths.tolist()
    return dict(summarize(scores, "eval_"), **key_by_mode(scores, targets, "eval_"), eval_length=sum(lengths) / len(lengths))


def make_quick_eval(a, comp, policy, device, log):
    """In-training evaluation of the offline methods: the first --eval-captions dev captions x 4 samples."""
    prompts = load_prompts(a.prompts, "dev")[:a.eval_captions]
    pool = RewardPool(a.reward_workers)

    def quick_eval(step):
        log.log(step=step, **dev_scores(policy, lambda caps: comp.prefix(caps, device), prompts, pool, a.max_steps))

    quick_eval.close = pool.close
    return quick_eval


SCORE_COLS = ("reward", "key_exact", "key", "instruments", "valid", "pc_entropy", "length", "n_notes", "duration_s",
              "kl_to_base")


def save_scores(path, prompts, records, meta: Dict):
    """Per-sample scores as a small gzipped JSON: {"location": [...], "cols": {name: captions x samples}}.

    This is what the results tables are built from (compare.py); samples.pt stays on the cluster."""
    import gzip
    by = [[] for _ in prompts]
    for r in sorted(records, key=lambda r: (r["prompt"], r["sample"])):
        by[r["prompt"]].append(r["scores"])
    cols = {c: [[round(float(s[c]), 4) for s in row] for row in by] for c in SCORE_COLS if c in records[0]["scores"]}
    with gzip.open(path, "wt") as f:
        json.dump({"meta": meta, "location": [p.location for p in prompts], "cols": cols}, f)


# --- Logging / misc --------------------------------------------------------------

class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")
        self.t0 = time.time()

    def log(self, **kv):
        kv["elapsed_s"] = round(time.time() - self.t0, 1)
        self.f.write(json.dumps(kv) + "\n")
        self.f.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items()), flush=True)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        # Runs that share a GPU must not cache memory the others need (slurm/rl/pack.slurm sets this).
        if os.environ.get("GPU_MEM_FRACTION"):
            torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRACTION"]))
        # 3.5x faster updates. Sampler and trainer then differ by at most 0.014 in log-probability per step
        # (mean 0.0005; src/bench_rl.py), far below the clip range of 0.2.
        torch.backends.cuda.matmul.allow_tf32 = True
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _FreeFields(argparse.Action):
    """Switches the sampler when the option is read, so every script has it without extra code."""

    def __call__(self, parser, namespace, values, option_string=None):
        import rl_policy
        rl_policy.use_rules("free")
        setattr(namespace, self.dest, True)


def add_model_args(p):
    p.add_argument("--free-fields", nargs=0, action=_FreeFields, default=False,
                   help="sampler of all runs up to Phase 1, which can write notes without a pitch (see rl_policy.py)")
    p.add_argument("--gpt-ckpt", default="hf_ckpt/checkpoints/compound_best.pt")
    p.add_argument("--clap-ckpt", default="hf_ckpt/checkpoints/clap_compound_best.pt")
    p.add_argument("--prefix-ckpt", default="hf_ckpt/checkpoints/prefix_projector_best.pt")
    p.add_argument("--prompts", default="amaai-lab/MidiCaps",
                   help="HF dataset id or local .jsonl/.json/.parquet/.csv with MidiCaps columns")
    p.add_argument("--max-steps", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward-workers", type=int, default=0)
    p.add_argument("--eval-captions", type=int, default=64, help="dev captions (x 4 samples) in the evaluation during training")
    return p
