import json

import numpy as np
import pytest

from invisirx import dataset as dsm
from invisirx.session import read_wav, write_wav


def _take(root, tid, prompt_id, text, mode="silent", status="accepted", group=None, n=8000, sim=False):
    rel = f"takes/s1/{tid}.wav"
    (root / "takes/s1").mkdir(parents=True, exist_ok=True)
    write_wav(root / rel, (np.sin(np.arange(n) / 5) * 3000).astype(np.int16))
    dsm.append(root, {"event": "take", "take_id": tid, "session": "s1", "prompt_id": prompt_id, "set": "math",
                      "kind": "question", "group": group, "text": text, "mode": mode, "wav": rel,
                      "duration_s": n / 8000, "loss_ratio": 0.0, "status": status, "reasons": [],
                      "simulated": sim})


def test_manifest_fold_status_and_truncated_line(tmp_path):
    _take(tmp_path, "t1", "math:a", "What is 2 plus 2?")
    _take(tmp_path, "t2", "math:b", "What is 3 plus 3?")
    dsm.set_status(tmp_path, "t1", "rejected", ["rejected_later: bad"])
    with open(tmp_path / dsm.MANIFEST, "a") as f:
        f.write('{"event": "take", "take_id": "t3", "trunc')  # crash mid-write
    ds = dsm.load(tmp_path)
    assert set(ds.takes) == {"t1", "t2"}
    assert ds.takes["t1"]["status"] == "rejected" and ds.takes["t1"]["reasons"] == ["rejected_later: bad"]
    assert [t["take_id"] for t in ds.accepted()] == ["t2"]
    assert ds.accepted_count("math:b", "silent") == 1 and ds.accepted_count("math:b", "whisper") == 0


def test_split_is_deterministic_and_keeps_passages_together():
    s = {dsm.split_of({"prompt_id": f"p:{i}", "group": "passages:g1"}) for i in range(50)}
    assert len(s) == 1
    counts = {k: 0 for k in dsm.SPLITS}
    for i in range(5000):
        counts[dsm.split_of({"prompt_id": f"x:{i}"})] += 1
    assert 400 < counts["test"] < 600 and 400 < counts["dev"] < 600
    assert dsm.split_of({"prompt_id": "x:1"}) == dsm.split_of({"prompt_id": "x:1", "group": None})


def test_export_audiofolder(tmp_path):
    root = tmp_path / "ds"
    for i in range(30):
        _take(root, f"t{i}", f"math:{i}", f"What is {i} plus 1?")
    _take(root, "w1", "math:0", "What is 0 plus 1?", mode="whisper")
    _take(root, "sim1", "math:99", "simulated", sim=True)
    _take(root, "bad", "math:98", "rejected", status="rejected")
    info = dsm.export(dsm.load(root), tmp_path / "out", modes=("silent",))
    assert sum(info["counts"].values()) == 30
    assert info["skipped"] == {"mode": 1, "simulated": 1}
    rows = []
    for sp in info["counts"]:
        rows += [json.loads(x) for x in (tmp_path / "out" / sp / "metadata.jsonl").read_text().splitlines()]
        for r in rows:
            if (tmp_path / "out" / sp / r["file_name"]).exists():
                pcm, rate = read_wav(tmp_path / "out" / sp / r["file_name"])
                assert rate == 16000 and len(pcm) == 16000
    assert {r["text"] for r in rows} == {f"What is {i} plus 1?" for i in range(30)}
    with pytest.raises(FileExistsError):
        dsm.export(dsm.load(root), tmp_path / "out")


def test_normalize_and_wer():
    assert dsm.normalize("What is 12 x 7?") == "what is twelve times seven"
    assert dsm.normalize("What is 15% of 80?") == "what is fifteen percent of eighty"
    assert dsm.normalize("What is 3/4 as a decimal?") == "what is three over four as a decimal"
    assert dsm.normalize("[BLANK_AUDIO] It's 2,500.") == "its two thousand five hundred"
    assert dsm.wer(["What is 12 times 7?"], ["what is twelve times seven"]) == 0
    assert dsm.wer(["a b c d"], ["a x c"]) == 0.5


def test_evaluate_with_fake_asr(tmp_path):
    for i in range(40):
        _take(tmp_path, f"t{i}", f"math:{i}", f"What is {i} plus 1?")
    ds = dsm.load(tmp_path)
    res = dsm.evaluate(ds, lambda pcm, rate: "what is one plus one", split=None)
    assert res["takes"] == 40
    allrow = next(r for r in res["summary"] if r["set"] == "ALL")
    assert 0 < allrow["wer"] < 0.3
    test_only = dsm.evaluate(ds, lambda pcm, rate: "", split="test")
    assert test_only["takes"] == sum(dsm.split_of(t) == "test" for t in ds.accepted())
