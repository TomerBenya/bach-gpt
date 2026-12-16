"""Frozen dev/test splits: no overlap, leaked files dropped but never replaced."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_splits as M  # noqa: E402
import rl_common as C  # noqa: E402


def _row(i, test=False, caption=None):
    return {"location": f"lmd_full/{i:04d}.mid", "caption": caption or f"Song number {i}.", "key": "C major",
            "instrument_summary": ["Piano"], "instrument_numbers_sorted": [0], "test_set": test}


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "N_TEST", 20)
    monkeypatch.setattr(M, "N_DEV", 10)
    rows = [_row(i) for i in range(100)] + [_row(i, True) for i in range(100, 140)]
    f = tmp_path / "prompts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    original = M.original_test_prompts(C.usable_prompts(str(f))[1])
    # one training row repeats a test caption word for word, apart from case and spacing
    rows[5]["caption"] = original[0].caption.upper().replace(" ", "  ")
    f = tmp_path / "prompts_dup.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(f)


def _write(tmp_path, test, dev):
    d = tmp_path / "splits"
    d.mkdir()
    (d / "test.txt").write_text("".join(p.location + "\n" for p in test))
    (d / "dev.txt").write_text("".join(p.location + "\n" for p in dev))
    return d


def test_leaked_files_are_dropped_not_replaced(source):
    original = M.original_test_prompts(C.usable_prompts(source)[1])
    seen = {original[3].location, original[7].location, "lmd_full/0001.mid"}
    test, dev, leaked = M.build(source, {M.file_id(x) for x in seen})
    assert [p.location for p in test] == [p.location for p in original if p.location not in seen]
    assert {p.location for p in leaked} == {original[3].location, original[7].location}
    assert not {p.location for p in dev} & seen


def test_splits_are_disjoint_by_file_and_caption(source, tmp_path):
    test, dev, _ = M.build(source, set())
    d = _write(tmp_path, test, dev)
    got = {s: C.load_prompts(source, s, d) for s in ("train", "dev", "test")}
    assert [p.location for p in got["test"]] == [p.location for p in test]      # order kept
    assert [p.location for p in got["dev"]] == [p.location for p in dev]
    for key in (lambda p: p.location, lambda p: C.caption_key(p.caption)):
        sets = [{key(p) for p in got[s]} for s in got]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    official = {p.location for p in C.usable_prompts(source)[1]}
    assert not official & {p.location for p in got["train"]}
    assert len(got["train"]) == 100 - 10 - 1                                    # dev and the duplicate


def test_missing_split_files_fail_loudly(source, tmp_path):
    with pytest.raises(FileNotFoundError):
        C.load_prompts(source, "train", tmp_path / "nowhere")


def test_split_file_not_in_source_fails(source, tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "test.txt").write_text("lmd_full/unknown.mid\n")
    (d / "dev.txt").write_text("")
    with pytest.raises(ValueError):
        C.load_prompts(source, "test", d)


def test_dev_only_swaps_leaked_rows_when_the_base_list_arrives(source):
    _, before, _ = M.build(source, set())
    gone = {before[2].location, before[5].location}
    _, after, _ = M.build(source, {M.file_id(x) for x in gone})
    kept = [p.location for p in before if p.location not in gone]
    assert len(after) == len(before) and [p.location for p in after][: len(kept)] == kept


def test_base_list_formats_give_the_same_ids(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.txt"
    a.write_text(json.dumps({"path": "data/midicaps/lmd_full/1/1abc.mid", "caption": "x"}) + "\n"
                 + json.dumps({"location": "lmd_full/2/2def.mid"}) + "\n")
    b.write_text("1abc.mid\ndata/lmd_sample_10000/2def.mid\n\n")
    assert M.base_file_ids(str(a)) == M.base_file_ids(str(b)) == {"1abc", "2def"}


def test_provisional_then_final_then_frozen(source, tmp_path, monkeypatch, capsys):
    out = tmp_path / "splits"
    original = M.original_test_prompts(C.usable_prompts(source)[1])
    lst = tmp_path / "list.txt"
    lst.write_text(original[0].location + "\nlmd_full/0002.mid\n")

    def make(*args):
        monkeypatch.setattr(sys, "argv", ["make_splits", "--prompts", source, "--out", str(out), *args])
        M.main()
    make("--no-base-list")
    C.load_prompts(source, "test", out)
    assert "PROVISIONAL" in capsys.readouterr().out
    make("--base-list", str(lst))                       # provisional splits may be replaced
    assert (out / "test_leaked.txt").read_text().split() == [original[0].location]
    capsys.readouterr()
    assert len(C.load_prompts(source, "test", out)) == 19
    assert "PROVISIONAL" not in capsys.readouterr().out
    with pytest.raises(SystemExit):                     # final splits are frozen
        make("--base-list", str(lst))


def test_near_copies_of_base_files_count_as_leaked(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(M, "N_USED", 8)
    usable_train, usable_test = C.usable_prompts(source)
    original = M.original_test_prompts(usable_test)
    ids = [M.file_id(p.location) for p in usable_train + usable_test]
    cluster, copies = np.arange(len(ids)), np.zeros(len(ids), int)
    at = {i: k for k, i in enumerate(ids)}
    seen, twin = M.file_id(usable_train[0].location), M.file_id(original[3].location)
    cluster[at[twin]] = cluster[at[seen]]                                   # a test piece is a version of a seen file
    copies[[at[twin], at[seen]]] = 1
    drums = M.file_id(usable_train[1].location)                              # a seen piece without melody must not
    cluster[[at[drums], at[M.file_id(original[5].location)]]] = -1          # count as a version of all others like it
    np.savez(tmp_path / "c.npz", ids=np.array(ids), cluster=cluster, copies=copies)
    (tmp_path / "base.txt").write_text(f"{seen}.mid\n{drums}.mid\n")
    out = tmp_path / "s"
    monkeypatch.setattr(sys, "argv", ["make_splits", "--prompts", source, "--out", str(out),
                                      "--base-list", str(tmp_path / "base.txt"), "--copies", str(tmp_path / "c.npz")])
    M.main()
    assert (out / "test_leaked.txt").read_text().split() == [original[3].location]
    assert (out / "test_untouched.txt").read_text().split() == [p.location for p in original[8:]]
    assert "0 in the base list, 1 near-copies" in capsys.readouterr().out
    alone = (out / "test_no_copies.txt").read_text().split()
    test = (out / "test.txt").read_text().split()
    assert set(alone) == set(test) and original[3].location not in test
    assert {seen, drums}.isdisjoint(M.file_id(l) for l in (out / "dev.txt").read_text().split())
