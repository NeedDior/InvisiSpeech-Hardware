#!/usr/bin/env python3
"""Ask the math and English questions through the whole chain and grade the spoken replies.

    python run_questions.py hear    --conditions clear vibration unvoiced --asr base.en small.en
    python run_questions.py answer  --backend ollama
    python run_questions.py chunks  --backend ollama --asr small.en
    python run_questions.py report

`hear` makes the audio, streams it and writes what Whisper heard. `answer` runs each distinct
transcript through the response stage, including speech output. `chunks` sends each long question as
separate recordings in one conversation; `pause` sends them through `invisitalk follow`, which joins
them. `report` writes the tables.
Steps are separate because they have different costs; each one skips work already done.
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chain
from invisitalk import qa_eval
from invisitalk.metrics import wer

HERE = Path(__file__).resolve().parent
SHORT = chain.ROOT / "responder" / "eval" / "math_english_v1.jsonl"
LONG = HERE / "questions" / "long_v1.jsonl"


def items(which: str) -> list[dict]:
    """Every utterance to record. Long questions come whole and as separate chunks."""
    out = []
    if which in ("short", "all"):
        out += [{**q, "utt": q["id"], "text": q["prompt"]} for q in chain.load_questions(SHORT)]
    if which in ("long", "all"):
        for q in chain.load_questions(LONG):
            out.append({**q, "utt": q["id"], "text": " ".join(q["chunks"])})
            out += [{**q, "utt": f"{q['id']}_c{i}", "text": c} for i, c in enumerate(q["chunks"])]
    return out


_S: dict = {}


def _hear_one(job):
    q, spk, cond, asr_names, out = job
    if "tts" not in _S:
        _S["tts"] = chain.sim_models.make_tts(num_threads=1)
    rows = []
    stem = f"{q['utt']}_{cond}"
    side = Path(out) / f"{stem}.json"
    if not side.exists():
        speech = chain.sim_models.synthesize(_S["tts"], q["text"], spk)
        res, _ = chain.receive(Path(out), stem, packets=chain.firmware_packets(chain.sensor(speech, cond)))
        assert len(res.wavs) == 1 and res.error is None, (stem, res)
    from invisirx.session import read_wav
    from invisirx.transcribe import WhisperTranscriber
    meta = json.loads(side.read_text())
    pcm, rate = read_wav(side.with_suffix(".wav"))
    for name in asr_names:
        if name not in _S:
            _S[name] = WhisperTranscriber(name, chain.RX_MODELS, num_threads=1)
        text = _S[name].transcribe(pcm, rate)
        rows.append({"utt": q["utt"], "id": q["id"], "condition": cond, "asr": name, "speaker": spk,
                     "said": q["text"], "heard": text, "wer": wer(q["text"], text),
                     "loss_ratio": meta["loss_ratio"], "duration_s": meta["duration_s"]})
    return rows


def cmd_hear(a):
    chain.build_harness()
    voices = chain.speakers()
    qs = items(a.which)
    order = {qid: i for i, qid in enumerate(dict.fromkeys(q["id"] for q in qs))}
    jobs = [(q, voices[order[q["id"]] % len(voices)], c, a.asr, str(a.out / "rec"))
            for c in a.conditions for q in qs]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_hear_one, jobs):
            rows += r
    f = a.out / "heard.jsonl"
    old = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    new = {(r["utt"], r["condition"], r["asr"]) for r in rows}
    rows = [r for r in old if (r["utt"], r["condition"], r["asr"]) not in new] + rows
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} transcripts in {f}")


def cmd_answer(a):
    from invisitalk.llm import make_backend
    from invisitalk.pipeline import Responder
    from invisitalk.speech import Tts, WavPlayer

    f = a.out / f"answers_{a.backend}.jsonl"
    done = {json.loads(x)["text"] for x in f.read_text().splitlines()} if f.exists() else set()
    heard = [json.loads(x) for x in (a.out / "heard.jsonl").read_text().splitlines()]
    texts = [q["text"] for q in items("all") if "_c" not in q["utt"]] if a.typed else []
    texts += [r["heard"] for r in heard if "_c" not in r["utt"]
              and r["condition"] in a.conditions and r["asr"] in a.asr]
    todo = [t for t in dict.fromkeys(texts) if t not in done]
    player = WavPlayer(a.out / "reply.wav")
    r = Responder(make_backend(a.backend), Tts(), player)
    with open(f, "a") as fh:
        for i, t in enumerate(todo):
            r.reset()
            turn = r.handle(t)
            fh.write(json.dumps({"text": t, **turn.to_dict()}) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def cmd_chunks(a):
    """Long questions mouthed as two to four separate recordings, in one conversation."""
    from invisitalk.llm import make_backend
    from invisitalk.pipeline import Responder

    heard = [json.loads(x) for x in (a.out / "heard.jsonl").read_text().splitlines()]
    r = Responder(make_backend(a.backend))
    with open(a.out / f"chunks_{a.backend}.jsonl", "w") as fh:
        for cond in a.conditions:
            for q in chain.load_questions(LONG):
                parts = [h["heard"] for i in range(len(q["chunks"])) for h in heard
                         if h["utt"] == f"{q['id']}_c{i}" and h["condition"] == cond and h["asr"] == a.asr[-1]]
                r.reset()
                turns = [r.handle(t) for t in parts]
                replies = [t.reply_raw or "" for t in turns]
                r.reset()
                joined = r.handle(" ".join(parts)).reply_raw or ""   # same transcripts, sent as one request
                row = {"id": q["id"], "condition": cond, "heard": parts, "replies": replies, "joined_reply": joined,
                       "joined_correct": qa_eval.grade(q, joined),
                       "correct": qa_eval.grade(q, replies[-1]), "early_replies": sum(bool(x) for x in replies[:-1])}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(cond, q["id"], row["correct"], replies, "| joined:", row["joined_correct"], joined, flush=True)


def cmd_pause(a):
    """Long questions in pieces through the real `invisitalk follow`: recordings 1.5 s apart, 3 s pause."""
    import os
    import shutil
    import time

    from invisitalk.cli import main as talk

    heard = {(h["utt"], h["condition"]): h for x in (a.out / "heard.jsonl").read_text().splitlines()
             for h in [json.loads(x)] if h["asr"] == a.asr[-1]}
    f = a.out / f"pause_{a.backend}.jsonl"
    f.write_text("")
    for cond in a.conditions:
        for q in chain.load_questions(LONG):
            d = a.out / "pause" / f"{q['id']}_{cond}"
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            t, sides = time.time() - 300, []
            for i in range(len(q["chunks"])):
                stem = f"{q['id']}_c{i}_{cond}"
                meta = json.loads((a.out / "rec" / f"{stem}.json").read_text())
                meta["transcript"] = {"text": heard[f"{q['id']}_c{i}", cond]["heard"], "reliable": True}
                # The files were made faster than real time; give them the times a person would produce.
                meta["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
                t += meta["duration_s"]
                shutil.copy(a.out / "rec" / f"{stem}.packets.bin", d)
                os.utime(d / f"{stem}.packets.bin", (t, t))
                t += 1.5
                sides.append(d / f"{stem}.json")
                sides[-1].write_text(json.dumps(meta))
                os.utime(sides[-1], (t, t))
            assert talk(["follow", str(d), "--include-existing", "--exit-after", "1", "--backend", a.backend,
                         "--out-wav", str(d)]) == 0
            metas = [json.loads(s.read_text())["response"] for s in sides]
            reply = metas[0]["reply_spoken"] or ""
            row = {"id": q["id"], "condition": cond, "heard": metas[0]["input_text"], "reply": reply,
                   "answers": sum("outcome" in m for m in metas), "correct": qa_eval.grade(q, reply)}
            with open(f, "a") as fh:
                fh.write(json.dumps(row) + "\n")


def score(a):
    """(condition, asr) -> list of graded rows, one per question."""
    ans = {}
    for x in (a.out / f"answers_{a.backend}.jsonl").read_text().splitlines():
        d = json.loads(x)
        ans[d["text"]] = d
    qs = {q["utt"]: q for q in items("all") if "_c" not in q["utt"]}
    out: dict = {}
    for u, q in qs.items():
        if q["text"] in ans:
            out.setdefault(("typed", "-"), []).append((q, q["text"], 0.0, ans[q["text"]]))
    for x in (a.out / "heard.jsonl").read_text().splitlines():
        h = json.loads(x)
        if h["utt"] in qs and h["heard"] in ans:
            out.setdefault((h["condition"], h["asr"]), []).append(
                (qs[h["utt"]], h["heard"], h["wer"], ans[h["heard"]]))
    return {k: v for k, v in out.items() if len(v) == len(qs)}  # only complete sets are comparable


def cmd_report(a):
    lines = ["| Input | Whisper | Word errors | Short math | Short English | Long questions | "
             "Median time to first sound | Slowest |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    wrong = []
    for (cond, asr), rows in score(a).items():
        g = {"math": [], "english": [], "long": []}
        for q, heard, w, d in rows:
            reply = d["reply_spoken"] or ""
            ok = qa_eval.grade(q, reply)
            g["long" if q["id"].startswith("l") else q["category"].split("_")[0]].append(ok)
            if not ok:
                wrong.append(f"- {cond}, {asr}, {q['id']}: heard {heard!r}; reply {reply!r} ({d['outcome']})")
        t = [d["timing_s"]["to_first_audio"] for *_, d in rows if "to_first_audio" in d["timing_s"]]
        frac = {k: f"{sum(v)}/{len(v)}" if v else "-" for k, v in g.items()}
        lines.append(f"| {cond} | {asr} | {statistics.mean(r[2] for r in rows):.1%} | {frac['math']} | "
                     f"{frac['english']} | {frac['long']} | {statistics.median(t):.1f} s | {max(t):.1f} s |")
    text = "\n".join(lines) + "\n\nWrong answers:\n\n" + "\n".join(wrong) + "\n"
    (a.out / f"report_{a.backend}.md").write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["hear", "answer", "chunks", "pause", "report"])
    p.add_argument("--which", choices=["short", "long", "all"], default="all")
    p.add_argument("--conditions", nargs="+", default=list(chain.CONDITIONS), choices=list(chain.CONDITIONS))
    p.add_argument("--asr", nargs="+", default=["base.en", "small.en"])
    p.add_argument("--backend", default="ollama")
    p.add_argument("--no-typed", dest="typed", action="store_false", help="skip the perfect-transcript baseline")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "questions")
    a = p.parse_args()
    (a.out / "rec").mkdir(parents=True, exist_ok=True)
    {"hear": cmd_hear, "answer": cmd_answer, "chunks": cmd_chunks, "pause": cmd_pause, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
