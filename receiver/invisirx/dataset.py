"""The labelled dataset built by `collect`: manifest, progress, splits, export, baseline WER.

Layout (default folder: recordings/dataset, which git ignores):

    manifest.jsonl                  append-only log, one JSON object per line
    takes/<session>/<take>.wav      8 kHz mono int16, as received
    takes/<session>/<take>.json     the receiver's sidecar (loss, device info, timing ...)
    takes/<session>/<take>.packets.bin   raw BLE log, decodable again with `replay`

Manifest lines have an "event":

    session   a collection session started (speaker, mode, placement, device, software)
    take      a take was saved; "status" is "accepted" or "rejected" with "reasons"
    status    a later change of a take's status (`dataset reject`, or a redo)

The file is only ever appended to, so a crash cannot corrupt earlier lines and
every decision stays visible. `load()` folds the events into the current state.

Splits are assigned by a hash of the prompt (passage chunks: of the whole
passage), not at random. A prompt therefore stays in the same split however
much data is added later, every take of it goes to the same split, and test
prompts are never seen in training. That is what makes the test WER an honest
measure of generalisation to new sentences.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


MANIFEST = "manifest.jsonl"
SPLITS = ("train", "dev", "test")
MODES = ("silent", "whisper", "voiced")


# ------------------------------------------------------------- manifest ----
@dataclass
class Dataset:
    root: Path
    sessions: dict[str, dict] = field(default_factory=dict)
    takes: dict[str, dict] = field(default_factory=dict)       # take_id -> folded take record

    @property
    def manifest(self) -> Path:
        return self.root / MANIFEST

    def accepted(self, mode: str | None = None, include_rest: bool = False) -> list[dict]:
        """Accepted labelled takes. Rest recordings (no label) only with include_rest."""
        return [t for t in self.takes.values() if t["status"] == "accepted" and (mode is None or t["mode"] == mode)
                and (include_rest or t.get("kind") != "rest")]

    def accepted_count(self, prompt_id: str, mode: str) -> int:
        return sum(1 for t in self.takes.values()
                   if t["prompt_id"] == prompt_id and t["mode"] == mode and t["status"] == "accepted")


def append(root: Path, record: dict) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    record = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
    with open(root / MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def load(root: Path) -> Dataset:
    ds = Dataset(Path(root))
    if not ds.manifest.exists():
        return ds
    for n, line in enumerate(ds.manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            # A line cut short by a crash or full disk. Earlier lines are intact; skip it.
            continue
        ev = r.get("event")
        if ev == "session":
            ds.sessions[r["session"]] = r
        elif ev == "take":
            ds.takes[r["take_id"]] = dict(r)
        elif ev == "status" and r.get("take_id") in ds.takes:
            t = ds.takes[r["take_id"]]
            t["status"] = r["status"]
            t.setdefault("history", []).append({k: r.get(k) for k in ("utc", "status", "reasons")})
            if r.get("reasons"):
                t["reasons"] = r["reasons"]
    return ds


def set_status(root: Path, take_id: str, status: str, reasons: list[str] | None = None) -> None:
    append(root, {"event": "status", "take_id": take_id, "status": status, "reasons": reasons or []})


# --------------------------------------------------------------- splits ----
def split_of(take_or_prompt: dict, dev: float = 0.1, test: float = 0.1) -> str:
    """Deterministic split from the prompt's group (passage) or id."""
    key = take_or_prompt.get("group") or take_or_prompt["prompt_id"]
    u = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if u < test:
        return "test"
    if u < test + dev:
        return "dev"
    return "train"


# ---------------------------------------------------------------- stats ----
def stats(ds: Dataset) -> dict:
    by = defaultdict(lambda: {"accepted": 0, "rejected": 0, "seconds": 0.0, "prompts": set(), "loss": []})
    reasons = Counter()
    for t in ds.takes.values():
        if t.get("kind") == "rest":
            continue
        k = (t["mode"], t["set"])
        b = by[k]
        if t["status"] == "accepted":
            b["accepted"] += 1
            b["seconds"] += t.get("duration_s", 0.0)
            b["prompts"].add(t["prompt_id"])
            b["loss"].append(t.get("loss_ratio", 0.0))
        else:
            b["rejected"] += 1
            reasons.update(r.split(":")[0] for r in t.get("reasons", []))
    rows = []
    for (mode, s), b in sorted(by.items()):
        rows.append({"mode": mode, "set": s, "accepted": b["accepted"], "rejected": b["rejected"],
                     "unique_prompts": len(b["prompts"]), "minutes": b["seconds"] / 60,
                     "mean_loss": float(np.mean(b["loss"])) if b["loss"] else 0.0})
    acc = ds.accepted()
    return {"rows": rows, "sessions": len(ds.sessions), "accepted": len(acc),
            "rejected": sum(1 for t in ds.takes.values() if t["status"] != "accepted" and t.get("kind") != "rest"),
            "hours": sum(t.get("duration_s", 0.0) for t in acc) / 3600,
            "splits": dict(Counter(split_of(t) for t in acc)), "reject_reasons": dict(reasons)}


def format_stats(s: dict) -> str:
    out = [f"{s['accepted']} accepted takes ({s['hours'] * 60:.1f} min), {s['rejected']} rejected, "
           f"{s['sessions']} sessions. Splits (accepted takes): {s['splits']}",
           f"{'mode':8} {'set':14} {'takes':>6} {'rejected':>8} {'prompts':>7} {'minutes':>8} {'loss':>6}"]
    for r in s["rows"]:
        out.append(f"{r['mode']:8} {r['set']:14} {r['accepted']:6d} {r['rejected']:8d} {r['unique_prompts']:7d} "
                   f"{r['minutes']:8.1f} {100 * r['mean_loss']:5.2f}%")
    if s["reject_reasons"]:
        out.append("Rejected because: " + ", ".join(f"{k} x{v}" for k, v in s["reject_reasons"].items()))
    return "\n".join(out)


# --------------------------------------------------------------- export ----
def _resample(pcm: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if rate_in == rate_out:
        return np.asarray(pcm, dtype=np.int16)
    from scipy import signal

    g = np.gcd(rate_in, rate_out)
    y = signal.resample_poly(np.asarray(pcm, dtype=np.float64), rate_out // g, rate_in // g)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def export(ds: Dataset, out: Path, rate: int = 16000, modes: tuple[str, ...] | None = None,
           dev: float = 0.1, test: float = 0.1, include_simulated: bool = False) -> dict:
    """Write a Hugging Face `audiofolder` dataset: <split>/metadata.jsonl + <split>/*.wav.

    Load it with  datasets.load_dataset("audiofolder", data_dir=out)  and the columns
    `audio`, `text`, `mode`, `set`, `kind`, `prompt_id` are there for Whisper fine-tuning.
    """
    from .session import read_wav, write_wav

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new folder so exports never mix")
    rows = defaultdict(list)
    skipped = Counter()
    for t in sorted(ds.accepted(), key=lambda t: t["take_id"]):
        if modes and t["mode"] not in modes:
            skipped["mode"] += 1
            continue
        if t.get("simulated") and not include_simulated:
            skipped["simulated"] += 1
            continue
        src = ds.root / t["wav"]
        if not src.exists():
            skipped["missing_wav"] += 1
            continue
        sp = split_of(t, dev, test)
        pcm, r = read_wav(src)
        d = out / sp
        d.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", t["take_id"]) + ".wav"
        write_wav(d / name, _resample(pcm, r, rate), rate)
        rows[sp].append({"file_name": name, "text": t["text"], "mode": t["mode"], "set": t["set"],
                         "kind": t["kind"], "prompt_id": t["prompt_id"], "speaker": t.get("speaker"),
                         "session": t["session"], "duration_s": round(len(pcm) / r, 3),
                         "loss_ratio": t.get("loss_ratio", 0.0)})
    for sp, rs in rows.items():
        with open(out / sp / "metadata.jsonl", "w", encoding="utf-8") as f:
            for row in rs:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    h = hashlib.sha256(ds.manifest.read_bytes()).hexdigest() if ds.manifest.exists() else None
    info = {"source": str(ds.root), "manifest_sha256": h, "rate_hz": rate, "split_rule":
            f"sha256(group or prompt_id): test < {test}, dev < {test + dev}, else train",
            "counts": {sp: len(rs) for sp, rs in rows.items()},
            "hours": {sp: sum(r["duration_s"] for r in rs) / 3600 for sp, rs in rows.items()},
            "skipped": dict(skipped), "modes": list(modes) if modes else "all",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "export_info.json").write_text(json.dumps(info, indent=2))
    return info


# ------------------------------------------------------------------ WER ----
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _num(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _num(n % 100))
    if n < 1_000_000:
        return _num(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + _num(n % 1000))
    return " ".join(_ONES[int(d)] for d in str(n))


def normalize(text: str) -> str:
    """Lower case, numbers as words, no punctuation. "What is 12 x 7?" == "what is twelve times seven"."""
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", t)          # Whisper tags like [BLANK_AUDIO]
    t = t.replace("%", " percent").replace("+", " plus ").replace("=", " equals ")
    t = re.sub(r"(\d)\s*[x×*]\s*(\d)", r"\1 times \2", t)
    t = re.sub(r"(\d)/(\d)", r"\1 over \2", t)
    t = re.sub(r"(\d)\.(\d)", r"\1 point \2", t)
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(r"\d+", lambda m: " " + _num(int(m.group())) + " ", t)
    t = t.replace("'", "")
    t = re.sub(r"[^a-z ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(refs: list[str], hyps: list[str]) -> float:
    errs = words = 0
    for r, h in zip(refs, hyps):
        rw, hw = normalize(r).split(), normalize(h).split()
        errs += edit_distance(rw, hw)
        words += len(rw)
    return errs / words if words else 0.0


def evaluate(ds: Dataset, transcribe, split: str | None = "test", modes: tuple[str, ...] | None = None,
             include_simulated: bool = False, limit: int | None = None) -> dict:
    """Run an ASR function (pcm, rate) -> text on accepted takes and report WER per mode and set.

    Before any fine-tuning this is the baseline; after, the same split shows the gain.
    """
    from .session import read_wav

    takes = [t for t in sorted(ds.accepted(), key=lambda t: t["take_id"])
             if (split is None or split_of(t) == split) and (not modes or t["mode"] in modes)
             and (include_simulated or not t.get("simulated"))]
    if limit:
        takes = takes[:limit]
    groups = defaultdict(lambda: ([], []))
    rows = []
    for t in takes:
        pcm, r = read_wav(ds.root / t["wav"])
        hyp = transcribe(pcm, r)
        rows.append({"take_id": t["take_id"], "mode": t["mode"], "set": t["set"], "ref": t["text"], "hyp": hyp,
                     "wer": wer([t["text"]], [hyp])})
        for key in ((t["mode"], t["set"]), (t["mode"], "ALL")):
            groups[key][0].append(t["text"])
            groups[key][1].append(hyp)
    summary = [{"mode": m, "set": s, "takes": len(r), "wer": wer(r, h),
                "exact": sum(normalize(a) == normalize(b) for a, b in zip(r, h)) / len(r)}
               for (m, s), (r, h) in sorted(groups.items())]
    return {"split": split or "all", "takes": len(takes), "summary": summary, "rows": rows}

