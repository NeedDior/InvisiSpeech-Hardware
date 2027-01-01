#!/usr/bin/env python3
"""How many questions are understood and answered correctly after training on one (simulated) speaker?

    python run_accuracy.py data                    # recordings for three synthetic speakers, no voice
    python run_accuracy.py train                   # base.en and small.en on each speaker's 306 prompts
    python run_accuracy.py hear --split tune       # questions that settings were chosen on
    python run_accuracy.py hear --split test       # questions used for nothing else; run once
    python run_accuracy.py answer                  # needs Ollama with qwen3.5:4b
    python run_accuracy.py report

Everything is simulated: a computer voice turned into shaped noise stands in for silent mouthing. The scores
compare versions of the software with each other. They do not predict scores on a real person.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import chain

sys.path.insert(0, str(chain.ROOT / "training"))
from invisirx import dataset as dsm  # noqa: E402
from invisirx.session import read_wav  # noqa: E402
from invisitalk import qa_eval  # noqa: E402
from invisitalk.pipeline import REPAIR_BELOW, Responder, distinct_readings  # noqa: E402
from invisitalk.textclean import clean_asr_text  # noqa: E402
from invisitrain import simulate  # noqa: E402
from run_limits import asks_again  # noqa: E402

HERE = Path(__file__).resolve().parent
VOICES = (100, 42, 312)
# name -> (model, beams). "before" is how PR 11 trained and read; "after" adds the larger model and the search.
SYSTEMS = {"plain base": ("base.en", 1), "before": ("acc{v}-base.en", 1), "before + search": ("acc{v}-base.en", 5),
           "small, no search": ("acc{v}-small.en", 1), "after": ("acc{v}-small.en", 5)}
RECIPES = {"base": ["--base", "base.en", "--epochs", "10", "--lr", "1e-3", "--no-decay"],
           "small": ["--base", "small.en"]}
BAD_WER = 0.2
_S: dict = {}


def graded() -> dict[str, dict]:
    """Questions whose answers can be checked automatically, by prompt id."""
    rows = {f"similar:{q['id']}": q for q in qa_eval.load()}
    return rows | {f"heldout:{q['id']}": q for q in chain.load_questions(HERE / "questions" / "heldout_v2.jsonl")}


def questions(split: str) -> list[dict]:
    tune = simulate.extra_questions()
    if split == "tune":
        return tune
    known = {dsm.normalize(p["text"]) for p in simulate.prompts() + tune}
    texts = [("heldout", q["id"], q["prompt"]) for q in chain.load_questions(HERE / "questions" / "heldout_v2.jsonl")]
    varied = (HERE / "questions" / "varied_v1.txt").read_text(encoding="utf-8").splitlines()
    texts += [("varied", f"{i:03d}", t) for i, t in enumerate(x for x in varied if x and not x.startswith("#"))]
    return [{"prompt_id": f"{s}:{i}", "set": s, "kind": "question", "group": None, "position": 0, "text": t}
            for s, i, t in texts if dsm.normalize(t) not in known]


def cmd_data(a):
    for v in a.voices:
        for name, items, takes in (("train", simulate.prompts(), 2), ("tune", questions("tune"), 1),
                                   ("test", questions("test"), 1)):
            if not (a.out / f"{name}{v}").exists():
                simulate.make(a.out / f"{name}{v}", v, items, takes, voiced=False, jobs=a.jobs)


def cmd_train(a):
    for v in a.voices:
        for size, recipe in RECIPES.items():
            subprocess.run([sys.executable, "-u", "-m", "invisitrain", "train", "--name", f"acc{v}-{size}.en", "--data",
                            str((a.out / f"train{v}").resolve()), "--include-simulated", "--no-voiced", *recipe],
                           cwd=chain.ROOT / "training", check=True)


def _hear(job) -> dict:
    from invisirx.whisper_scored import ScoredWhisper
    model, beams, wav = job
    if (model, beams) not in _S:
        _S[model, beams] = ScoredWhisper(model, num_threads=1, beams=beams)
    s = _S[model, beams].transcribe_scored(*read_wav(wav))
    return {"text": s.text, "confidence": s.confidence, "others": list(s.others)}


def heard_file(a, split: str, system: str, voice: int) -> Path:
    return a.out / "heard" / f"{split}-{system.replace(' ', '_')}-{voice}.jsonl"


def cmd_hear(a):
    (a.out / "heard").mkdir(parents=True, exist_ok=True)
    for v in a.voices:
        ds = dsm.load(a.out / f"{a.split}{v}")
        takes = sorted(ds.accepted(), key=lambda t: t["take_id"])
        for system, (model, beams) in SYSTEMS.items():
            f = heard_file(a, a.split, system, v)
            if f.exists():
                continue
            with ProcessPoolExecutor(a.jobs) as pool:
                rows = list(pool.map(_hear, [(model.format(v=v), beams, ds.root / t["wav"]) for t in takes], chunksize=2))
            f.write_text("".join(json.dumps({"id": t["prompt_id"], "voice": v, "ref": t["text"], **r}) + "\n"
                                 for t, r in zip(takes, rows)), encoding="utf-8")
            print(v, system, show(words(json.loads(x) for x in f.read_text().splitlines())), flush=True)


def words(rows) -> dict:
    """Word errors and the share of questions with every word right."""
    e = n = exact = count = 0
    for r in rows:
        ref, hyp = dsm.normalize(r["ref"]).split(), dsm.normalize(r["text"]).split()
        d = dsm.edit_distance(ref, hyp)
        e, n, exact, count = e + d, n + len(ref), exact + (d == 0), count + 1
    return {"wer": e / n, "exact": exact, "n": count}


def show(w: dict) -> str:
    return f"{100 * w['wer']:.1f}% | {w['exact']}/{w['n']}"


def read(f: Path) -> list[dict]:
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x] if f.exists() else []


def rows_of(a, split: str, system: str) -> list[dict]:
    return [r for v in a.voices for r in read(heard_file(a, split, system, v))]


# what the response stage is given: the text as typed, only the best reading, or the other readings as well
INPUTS = {"typed": ("after", "typed"), "before": ("before", "best"), "after, no repair": ("after", "best"),
          "after": ("after", "repair")}


def request(r: dict, how: str) -> tuple[str, tuple[str, ...]]:
    repair = how == "repair" and (r["confidence"] or 0) < REPAIR_BELOW
    return (r["ref"], ()) if how == "typed" else (r["text"], tuple(r["others"]) if repair else ())


def cmd_answer(a):
    """Every distinct input is answered once, as a fresh conversation. Questions without a checkable answer only
    go through the repair step, to see whether it gets the words right."""
    from invisitalk.llm import make_backend
    responder = Responder(make_backend(a.backend), min_confidence=0, repair_below=REPAIR_BELOW)
    f = a.out / "answers.jsonl"
    done = {(r["text"], tuple(r["others"])) for r in read(f)}
    with f.open("a", encoding="utf-8") as out:
        for system, how in (INPUTS[i] for i in a.inputs):
            for r in rows_of(a, a.split, system):
                text, others = request(r, how)
                if (text, others) in done or (r["id"] not in graded() and not others):
                    continue
                if r["id"] not in graded():
                    readings = distinct_readings(clean_asr_text(text).text, others)
                    row = {"text": text, "others": others,
                           "understood": responder._repair(readings) if len(readings) > 1 else readings[0]}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    done.add((text, others))
                    continue
                responder.reset()
                t = responder.handle(text, others=others, confidence=0.0 if others else None)
                if t.outcome == "llm_error":
                    raise SystemExit(f"the AI model failed: {t.error}")
                out.write(json.dumps({"text": text, "others": others, "understood": t.clean["text"],
                                      "reply": t.reply_raw, "outcome": t.outcome,
                                      "llm_s": t.timing_s.get("llm")}) + "\n")
                out.flush()
                done.add((text, others))


def outcome(r: dict, how: str, answers: dict, cutoff: float = 0.0) -> str:
    if how != "typed" and r["confidence"] is not None and r["confidence"] < cutoff:
        return "asked"
    x = answers[request(r, how)]
    if x["outcome"] in ("answered", "math_direct") and qa_eval.grade(graded()[r["id"]], x["reply"] or ""):
        return "right"
    return "asked" if x["outcome"] not in ("answered", "math_direct") or asks_again(x["reply"] or "") else "wrong"


def spread(per_question: dict[str, list[float]], reps: int = 2000) -> tuple[float, float]:
    """95% range of a mean, resampling questions (the speakers are the same throughout)."""
    g = np.array([(sum(v), len(v)) for v in per_question.values()], float)
    s = g[np.random.default_rng(0).integers(0, len(g), (reps, len(g)))].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return float(lo), float(hi)


def cmd_report(a):
    for split in ("tune", "test"):
        print(f"\n## {split}\n\n| Version | Set | Word errors | Every word right |\n| --- | --- | --- | --- |")
        for system in SYSTEMS:
            rows = rows_of(a, split, system)
            for s in sorted({r["id"].split(":")[0] for r in rows}):
                print(f"| {system} | {s} | {show(words(r for r in rows if r['id'].startswith(s + ':')))} |")
        answers = {(r["text"], tuple(r["others"])): r for r in read(a.out / "answers.jsonl")}
        rows = rows_of(a, split, "after")
        if rows and all(request(r, "repair") in answers for r in rows if request(r, "repair")[1]):
            fixed = [{**r, "text": answers[request(r, "repair")]["understood"]} if request(r, "repair")[1] else r
                     for r in rows]
            for s in sorted({r["id"].split(":")[0] for r in rows}):
                print(f"| after + repair | {s} | {show(words(r for r in fixed if r['id'].startswith(s + ':')))} |")
        print("\n| Version | Cutoff | Badly misheard, caught | Good, asked again anyway |\n| --- | --- | --- | --- |")
        for system in ("before", "after"):
            rows = rows_of(a, split, system)
            bad = [words([r])["wer"] > BAD_WER for r in rows]
            for c in (0.70, 0.74, 0.78, 0.82, 0.86, 0.90) if rows else ():
                low = [r["confidence"] < c for r in rows]
                print(f"| {system} | {c:.2f} | {sum(b and x for b, x in zip(bad, low))}/{sum(bad)} "
                      f"| {sum(x and not b for b, x in zip(bad, low))}/{len(bad) - sum(bad)} |")
        print("\n| Input | Cutoff | Right | Asked again | Wrong |\n| --- | --- | --- | --- | --- |")
        scored: dict = {}
        for name, (system, how) in INPUTS.items():
            rows = [r for r in rows_of(a, split, system) if r["id"] in graded()]
            if not rows or any(request(r, how) not in answers for r in rows):
                continue
            for c in (0.0,) if how == "typed" else (0.0, 0.74, 0.82):
                got = [outcome(r, how, answers, c) for r in rows]
                if c == 0:
                    scored[name] = {(r["id"], r["voice"]): g == "right" for r, g in zip(rows, got)}
                print(f"| {name} | {c or 'off'} | {got.count('right')}/{len(got)} | {got.count('asked')} | {got.count('wrong')} |")
        for x, y in (("before", "after"), ("before", "after, no repair"), ("after, no repair", "after")):
            if x in scored and y in scored:
                per: dict = {}
                for k in scored[x]:
                    per.setdefault(k[0], []).append(float(scored[y][k]) - float(scored[x][k]))
                lo, hi = spread(per)
                mean = np.mean([d for v in per.values() for d in v])
                print(f"\n{x} -> {y}: {100 * mean:+.1f} points right (95% range {100 * lo:+.1f} to {100 * hi:+.1f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "accuracy")
    p.add_argument("--voices", type=int, nargs="+", default=VOICES)
    p.add_argument("--jobs", type=int, default=4)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("data", "train", "report"):
        sub.add_parser(name)
    for name in ("hear", "answer"):
        s = sub.add_parser(name)
        s.add_argument("--split", choices=("tune", "test"), default="test")
    s.add_argument("--inputs", nargs="+", choices=list(INPUTS), default=list(INPUTS))
    s.add_argument("--backend", default="ollama")
    a = p.parse_args()
    {"data": cmd_data, "train": cmd_train, "hear": cmd_hear, "answer": cmd_answer, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
