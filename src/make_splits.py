"""Build the frozen dev/test splits in splits/ and report base-model leakage.

  python src/make_splits.py --base-list splits/base_files_10k.txt --copies runs/near_copies.npz

--base-list names the files the base model, the CLAP model and the prefix projector
were trained on (rebuild_base_list.py): a plain list of file names, one per line, or a
captions jsonl. Files are matched by name, which in LMD is the MD5 of the content, so
the folder they sat in does not matter.

LMD holds many versions of the same song under different names. With --copies
(near_copies.py) a piece also counts as seen if it is a near-copy of a file in --base-list.

test.txt : the 512 captions every run before 2026-12-16 was evaluated on, minus the
           pieces the base model has seen. They are dropped, never replaced: a redraw
           would bring in captions that earlier RL runs trained on.
test_leaked.txt : the dropped ones.
test_untouched.txt : the test captions nobody looked at before 2026-12-16. The learning rate of
           the December runs was chosen on the first 128 of the original order.
test_no_copies.txt : the test captions whose piece has no near-copy anywhere in MidiCaps.
           No system can have trained on a version of these pieces, whatever files it used.
dev.txt  : 256 rows outside MidiCaps' official test set that the base model never saw
           and whose caption text does not also appear in the test captions.

The results are committed and frozen: an existing split is only overwritten with
--force, or when it is marked PROVISIONAL (built with --no-base-list).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

import rl_common as C

N_TEST, N_DEV, SEED = 512, 256, 17
N_USED = 128                        # test captions the December runs were tuned on
PATH_KEYS = ("location", "path", "midi_path", "midi", "file")


def file_id(path: str) -> str:
    return Path(path.strip()).stem


def base_file_ids(path: str) -> set:
    """File names (without folder and extension) from a captions jsonl or a plain list."""
    ids = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                rec = json.loads(line)
                ids.update(file_id(str(rec[k])) for k in PATH_KEYS if rec.get(k))
            elif line:
                ids.add(file_id(line))
    return ids


def with_near_copies(ids: set, copies: str) -> set:
    """ids plus every file that is a near-copy of one of them (same cluster in near_copies.py)."""
    c = np.load(copies)
    cluster = {i: k for i, k in zip(c["ids"].tolist(), c["cluster"].tolist()) if k >= 0}    # -1: no melody to compare
    seen = {cluster[i] for i in ids if i in cluster}
    return ids | {i for i, k in cluster.items() if k in seen}


def original_test_prompts(usable_test):
    """The held-out 512 exactly as the runs before 2026-12-16 drew them."""
    rows = list(usable_test)
    random.Random(SEED).shuffle(rows)
    return rows[:N_TEST]


def dev_pool(usable_train, original_test):
    """Candidates for dev in a fixed random order. Shuffled before filtering, so a new base list only
    swaps out the leaked rows."""
    texts = {C.caption_key(p.caption) for p in original_test}
    pool = [p for p in usable_train if C.caption_key(p.caption) not in texts]
    random.Random(SEED).shuffle(pool)
    return pool


def build(source: str, base_ids: set):
    usable_train, usable_test = C.usable_prompts(source)
    original = original_test_prompts(usable_test)
    test = [p for p in original if file_id(p.location) not in base_ids]
    leaked = [p for p in original if file_id(p.location) in base_ids]
    dev = [p for p in dev_pool(usable_train, original) if file_id(p.location) not in base_ids][:N_DEV]
    return test, dev, leaked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", default="data/midicaps_prompts.jsonl")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--base-list", help="files the base model was trained on (captions jsonl or plain list)")
    g.add_argument("--no-base-list", action="store_true",
                   help="the list is not available yet: build splits marked PROVISIONAL")
    p.add_argument("--copies", help="near_copies.py output: near-copies of base-model files count as seen too")
    p.add_argument("--out", type=Path, default=C.SPLITS_DIR)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    marker = a.out / "PROVISIONAL"
    if (a.out / "test.txt").exists() and not (a.force or marker.exists()):
        raise SystemExit(f"{a.out} holds final splits; they are frozen (--force to rebuild)")
    base = set()
    if a.base_list:
        base = base_file_ids(a.base_list)
        known = {file_id(q.location) for part in C.usable_prompts(a.prompts) for q in part}
        print(f"base-model files: {len(base)}, of which {len(base & known)} are usable MidiCaps rows")
        if len(base & known) < 0.5 * len(base):
            raise SystemExit("most names in --base-list are not MidiCaps files: wrong list?")
    seen = with_near_copies(base, a.copies) if a.copies else base
    test, dev, leaked = build(a.prompts, seen)
    a.out.mkdir(parents=True, exist_ok=True)
    used = {q.location for q in original_test_prompts(C.usable_prompts(a.prompts)[1])[:N_USED]}
    untouched = [q for q in test if q.location not in used]
    for name, rows in (("test", test), ("dev", dev), ("test_leaked", leaked), ("test_untouched", untouched)):
        (a.out / f"{name}.txt").write_text("".join(q.location + "\n" for q in rows))
    if a.copies:
        direct = sum(file_id(q.location) in base for q in leaked)
        print(f"leaked test files: {direct} in the base list, {len(leaked) - direct} near-copies of a file in it")
        c = np.load(a.copies)
        single = set(c["ids"][c["copies"] == 0])
        alone = [q for q in test if file_id(q.location) in single]
        (a.out / "test_no_copies.txt").write_text("".join(q.location + "\n" for q in alone))
        print(f"test captions without any near-copy in MidiCaps: {len(alone)}")
    if a.no_base_list:
        marker.write_text("Built without the list of files the base model was trained on, so dev and test may\n"
                          "contain some of them. Rebuild: python src/make_splits.py --base-list <list>\n")
        (a.out / "test_leaked.txt").unlink()
    else:
        marker.unlink(missing_ok=True)
    print(f"test {len(test)} ({len(leaked)} leaked files dropped), dev {len(dev)}, "
          f"train {len(C.load_prompts(a.prompts, 'train', a.out))}" + (" [PROVISIONAL]" if a.no_base_list else ""))


if __name__ == "__main__":
    main()
