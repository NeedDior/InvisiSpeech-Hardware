"""Math and English benchmark for the response stage.

``eval/math_english_v1.jsonl`` holds 58 requests written the way the recognizer
delivers them (lower case, no punctuation, some with typical ASR errors, marked
with a ``note``). Each item is graded automatically from the spoken reply:

* math: the expected number must appear in the reply (number words are converted,
  thousands separators removed), within the item's tolerance;
* spelling: the reply must spell the word letter by letter (N-E-C-...);
* other English items: one of the ``accept`` patterns must appear (case-insensitive regex).

It also records how discreet the replies are (words per reply) and the latency, and
runs every item as a fresh conversation, so items cannot help each other.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from .mathsolve import words_to_digits

DEFAULT_SET = Path(__file__).resolve().parents[1] / "eval" / "math_english_v1.jsonl"


def load(path: Path = DEFAULT_SET) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def numbers_in(text: str) -> list[float]:
    t = words_to_digits(text or "")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"(?<=\d) \. (?=\d)", ".", t)
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t)]


def spelled_letters(text: str) -> list[str]:
    """Every run of 3+ single letters separated by hyphens, spaces, commas or dots."""
    runs = re.findall(r"(?<![A-Za-z])[A-Za-z](?:[\s\-,.]+[A-Za-z](?![A-Za-z]))+", text or "")
    return ["".join(re.findall(r"[A-Za-z]", r)).lower() for r in runs if len(re.findall(r"[A-Za-z]", r)) >= 3]


def grade(item: dict, reply: str) -> bool:
    reply = reply or ""
    if "answer_number" in item:
        target, tol = float(item["answer_number"]), float(item.get("tolerance", 0.01))
        return any(abs(x - target) <= tol for x in numbers_in(reply))
    if "spell" in item:
        return item["spell"].lower() in spelled_letters(reply)
    return any(re.search(p, reply, re.I) for p in item["accept"])


def run(responder, items: list[dict], progress=None) -> dict:
    rows = []
    for it in items:
        responder.reset()
        t = responder.handle(it["prompt"], source=f"evalqa:{it['id']}")
        reply = t.reply_spoken or t.reply_raw or ""
        row = {"id": it["id"], "category": it["category"], "prompt": it["prompt"], "reply": reply,
               "correct": grade(it, reply), "outcome": t.outcome, "calcs": t.calcs,
               "words": len(reply.split()), "time_s": t.timing_s.get("llm", 0.0) + t.timing_s.get("clean", 0.0),
               "error": t.error}
        rows.append(row)
        if progress:
            progress(row)
    return {"rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    cats = sorted({r["category"] for r in rows})
    out = {}
    for c in cats + ["all_math", "all_english", "all"]:
        rs = [r for r in rows if r["category"] == c or c == "all" or
              (c == "all_math" and r["category"].startswith("math")) or
              (c == "all_english" and r["category"].startswith("english"))]
        if not rs:
            continue
        out[c] = {"n": len(rs), "correct": sum(r["correct"] for r in rs),
                  "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
                  "median_words": statistics.median(r["words"] for r in rs),
                  "median_time_s": round(statistics.median(r["time_s"] for r in rs), 3),
                  "max_time_s": round(max(r["time_s"] for r in rs), 3),
                  "direct_math": sum(r["outcome"] == "math_direct" for r in rs),
                  "errors": sum(r["outcome"] == "llm_error" for r in rs)}
    return out


def markdown(result: dict, title: str) -> str:
    s = result["summary"]
    lines = [f"# {title}", "", "| Category | Correct | Accuracy | Median words | Median time | Max time | Answered without LLM |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c, v in s.items():
        lines.append(f"| {c} | {v['correct']}/{v['n']} | {v['accuracy']:.0%} | {v['median_words']} | "
                     f"{v['median_time_s']:.2f} s | {v['max_time_s']:.2f} s | {v['direct_math']} |")
    wrong = [r for r in result["rows"] if not r["correct"]]
    if wrong:
        lines += ["", "Wrong:", ""] + [f"- {r['id']} `{r['prompt']}` -> {r['reply']!r}" for r in wrong]
    return "\n".join(lines) + "\n"
