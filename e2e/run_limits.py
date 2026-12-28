#!/usr/bin/env python3
"""Find what limits the simulated no-voice result, on questions the system was never tuned on.

    python run_limits.py make                                  # recordings, all conditions
    python run_limits.py hear   --asr parakeet --conditions unvoiced slow
    python run_limits.py answer typed unvoiced:turbo fuse:unvoiced:turbo:parakeet
    python run_limits.py report

An `answer` input is `typed`, `condition:recognizer`, or `fuse:condition:recognizer:recognizer`, which gives
the model both transcripts when they differ. Each step skips work already done. Everything here is simulated:
the numbers compare settings with each other and do not predict accuracy for a real sensor or real mouthing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import chain
from invisitalk import qa_eval
from invisitalk.metrics import wer
from invisitalk.textclean import clean_asr_text

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "questions" / "heldout_v2.jsonl"
WORDINGS = HERE / "questions" / "heldout_v2_wordings.jsonl"
RESULTS = HERE / "results"
HEARD, ANSWERS = RESULTS / "limits_heard.jsonl", RESULTS / "limits_answers.jsonl"

_VIB = chain.CONDITIONS["vibration"]
BANDWIDTHS, SNRS = (1000, 1500, 2500, 4000), (10, 20, 30)
chain.CONDITIONS.update({
    "nv_ideal": replace(_VIB, excitation="whisper", bc_lowpass_hz=None, snr_db=None),  # only the voice is gone
    "nv_lowpass": replace(_VIB, excitation="whisper", snr_db=None),                    # and the 1.5 kHz limit
    "nv_noise": replace(_VIB, excitation="whisper", bc_lowpass_hz=None),               # and 20 dB noise instead
    **{f"g_{b}_{s}": replace(_VIB, excitation="whisper", bc_lowpass_hz=None if b == 4000 else float(b),
                             snr_db=float(s)) for b in BANDWIDTHS for s in SNRS},
})
# name -> (condition, share of packets lost, mean burst length)
LOSS = {f"{short}_l{p}b{b}": (cond, p / 100, b) for short, cond in (("nv", "unvoiced"), ("vib", "vibration"))
        for p in (10, 30) for b in (1, 5)}
BASIC = ["clear", "vibration", "unvoiced"]
# The no-voice proxy again, with the question worded differently (only questions that hang on one word).
WORDED = ("longer", "context")
ALL = [*BASIC, *(c for c in chain.CONDITIONS if c not in BASIC), *LOSS, "slow", "twice", *WORDED]
RECOGNIZERS = ("tiny.en", "base.en", "small.en", "medium.en", "turbo", "parakeet")
_cache: dict = {}


def voices(questions: list[dict]) -> dict[str, int]:
    """Ten voices that sim/ and run_questions.py do not use."""
    pool = np.random.default_rng(2026).permutation(904)[6:16].tolist()
    order = np.random.default_rng(1).permutation(len(questions))
    return {q["id"]: int(pool[i % 10]) for q, i in zip(questions, order)}


def wordings() -> dict[str, dict]:
    return {r["id"]: r for r in chain.load_questions(WORDINGS)}


def variants(questions: list[dict], condition: str) -> list[dict]:
    """The questions as they are asked in this condition."""
    if condition not in WORDED:
        return questions
    other = wordings()
    return [{**q, "prompt": other[q["id"]][condition]} for q in questions if q["id"] in other]


def _say(text: str, speaker: int, speed: float) -> np.ndarray:
    audio = _cache["tts"].generate(chain.spell_out_numbers(text), sid=speaker, speed=speed)
    g = gcd(16000, audio.sample_rate)
    return resample_poly(np.asarray(audio.samples, float), 16000 // g, audio.sample_rate // g)


def make_one(job: tuple) -> None:
    q, speaker, name, out = job
    stem = f"{q['id']}_{name}"
    if (Path(out) / f"{stem}.json").exists():
        return
    if "tts" not in _cache:
        _cache["tts"] = chain.sim_models.make_tts(1)
    pad, condition, faults = np.zeros(4800), name, None
    if name == "slow":
        speech, condition = np.concatenate([pad, _say(q["prompt"], speaker, 0.7), pad]), "unvoiced"
    elif name == "twice":
        speech = np.concatenate([pad, _say(q["prompt"], speaker, 1.0), pad, pad, _say(q["prompt"], speaker, 0.9), pad])
        condition = "unvoiced"
    else:
        speech = chain.synthesize(_cache["tts"], q["prompt"], speaker)
    if name in WORDED:
        condition = "unvoiced"
    if name in LOSS:
        condition, share, burst = LOSS[name]
        start = share / (burst * (1 - share) + share) if burst > 1 else share
        faults = chain.Faults(device_drop_prob=start, device_burst_len=burst, seed=zlib.crc32(stem.encode()) & 0xFFFF)
    recording, _ = chain.receive(Path(out), stem, packets=chain.firmware_packets(chain.sensor(speech, condition)),
                                 faults=faults, keep_raw=False)
    if len(recording.wavs) != 1:
        raise RuntimeError(f"{stem}: expected one recording, got {len(recording.wavs)}")


class Parakeet:
    """NVIDIA Parakeet TDT 0.6B v2, a different kind of recognizer from Whisper."""

    def __init__(self, folder: Path):
        import sherpa_onnx
        part = {k: str(folder / f"{k}.int8.onnx") for k in ("encoder", "decoder", "joiner")}
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            **part, tokens=str(folder / "tokens.txt"), num_threads=1, model_type="nemo_transducer")

    def transcribe(self, pcm: np.ndarray, rate: int) -> str:
        from invisirx.transcribe import to_whisper_input
        stream = self.rec.create_stream()
        stream.accept_waveform(16000, to_whisper_input(pcm, rate))
        self.rec.decode_stream(stream)
        return stream.result.text.strip()


def hear_one(job: tuple) -> dict:
    asr, models, q, condition, rec = job
    from invisirx.session import read_wav
    if _cache.get("asr") != asr:
        if asr == "parakeet":
            _cache["rec"] = Parakeet(Path(models) / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
        else:
            from invisirx.transcribe import WhisperTranscriber
            _cache["rec"] = WhisperTranscriber(asr, Path(models), num_threads=1)
        _cache["asr"] = asr
    pcm, rate = read_wav(Path(rec) / f"{q['id']}_{condition}.wav")
    t0 = time.perf_counter()
    heard = _cache["rec"].transcribe(pcm, rate)
    return {"id": q["id"], "condition": condition, "asr": asr, "said": q["prompt"], "heard": heard,
            "wer": wer(q["prompt"], heard), "s": time.perf_counter() - t0}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def same(a: str, b: str) -> bool:
    a, b = (clean_asr_text(x).text.lower().rstrip(".?") for x in (a, b))
    return a == b


def model_input(spec: str, q: dict, heard: dict) -> str:
    """What the response stage is given for one `answer` input."""
    if spec == "typed":
        return q["prompt"]
    if spec.startswith("fuse:"):
        _, condition, first, second = spec.split(":")
        a, b = heard[condition, first, q["id"]], heard[condition, second, q["id"]]
        return a if same(a, b) else (f'Two recognizers heard the same request. The first heard: "{a}" '
                                     f'The second heard: "{b}"')
    condition, asr = spec.split(":")
    return heard[condition, asr, q["id"]]


def heard_index() -> dict:
    return {(r["condition"], r["asr"], r["id"]): r["heard"] for r in read(HEARD)}


def cmd_make(args, questions):
    chain.build_harness()
    args.out.mkdir(parents=True, exist_ok=True)
    who = voices(questions)
    jobs = [(q, who[q["id"]], c, str(args.out)) for c in args.conditions for q in variants(questions, c)]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(make_one, jobs, chunksize=4))


def cmd_hear(args, questions):
    done = {(r["id"], r["condition"], r["asr"]) for r in read(HEARD)}
    for asr in args.asr:
        jobs = [(asr, str(args.models), q, c, str(args.out)) for c in args.conditions for q in variants(questions, c)
                if (q["id"], c, asr) not in done]
        with ProcessPoolExecutor(args.jobs) as pool, open(HEARD, "a") as f:
            for row in pool.map(hear_one, jobs):
                f.write(json.dumps(row) + "\n")
                f.flush()


def cmd_answer(args, questions):
    from invisitalk.llm import make_backend
    from invisitalk.pipeline import Responder
    heard, done = heard_index(), {r["text"] for r in read(ANSWERS)}
    responder = Responder(make_backend(args.backend))
    with open(ANSWERS, "a") as f:
        for spec in args.inputs:
            for q in variants(questions, spec.split(":")[0]):
                text = model_input(spec, q, heard)
                if text in done:
                    continue
                responder.reset()
                turn = responder.handle(text)
                f.write(json.dumps({"text": text, "reply": turn.reply_raw, "outcome": turn.outcome,
                                    "calcs": turn.calcs, "llm_s": turn.timing_s.get("llm"),
                                    "error": turn.error}) + "\n")
                f.flush()
                done.add(text)


def score(spec: str, questions: list[dict], heard: dict, answers: dict) -> dict | None:
    out = {"math": 0, "english": 0, "asked_again": 0, "wrong": 0}
    for q in questions:
        try:
            row = answers[model_input(spec, q, heard)]
        except KeyError:
            return None
        reply = row["reply"] or ""
        answered = row["outcome"] in ("answered", "math_direct")
        if answered and qa_eval.grade(q, reply):
            out[q["category"].split("_")[0]] += 1
        elif not answered or asks_again(reply):
            out["asked_again"] += 1
        else:
            out["wrong"] += 1
    return out


def asks_again(reply: str) -> bool:
    low = reply.lower()
    return any(p in low for p in ("repeat", "say that again", "say it again", "rephrase", "didn't catch",
                                  "did not catch", "didn't understand", "could you clarify", "did you mean",
                                  "do you mean", "not sure what you"))


def keyword_heard(word: str, heard: str) -> bool:
    return word in "".join(ch if ch.isalpha() else " " for ch in heard.lower()).split()


def keyword_table() -> None:
    """How often the one word that matters came through."""
    words, heard = {k: v["word"] for k, v in wordings().items()}, heard_index()
    print(f"\n| Recognizer | How it was asked | Key word heard, of {len(words)} |\n| --- | --- | --- |")
    for asr in RECOGNIZERS:
        for cond in ("unvoiced", "slow", "twice", *WORDED):
            if all((cond, asr, i) in heard for i in words):
                print(f"| {asr} | {cond} | {sum(keyword_heard(w, heard[cond, asr, i]) for i, w in words.items())} |")


def cmd_report(args, questions):
    groups: dict = {}
    for r in read(HEARD):
        groups.setdefault((r["asr"], r["condition"]), []).append(r)
    math_ids = {q["id"] for q in questions if q["category"].startswith("math")}
    print("| Recognizer | Condition | Word errors | Math | English | Every word right | s per clip |\n" + "| --- " * 7 + "|")
    for (asr, cond), rows in sorted(groups.items()):
        if cond in ("twice", *WORDED):
            continue  # other words than the reference set, see keyword_table
        part = [statistics.mean(r["wer"] for r in rows if (r["id"] in math_ids) == m) for m in (True, False)]
        print(f"| {asr} | {cond} | {statistics.mean(r['wer'] for r in rows):.1%} | {part[0]:.1%} | {part[1]:.1%} "
              f"| {statistics.mean(r['wer'] == 0 for r in rows):.0%} | {statistics.mean(r['s'] for r in rows):.1f} |")
    keyword_table()
    heard, answers = heard_index(), {r["text"]: r for r in read(ANSWERS)}
    print("\n| Input | Math /80 | English /70 | All /150 | Asked again | Wrong answer |\n" + "| --- " * 6 + "|")
    for spec in (x for x in args.inputs if x.split(":")[0] not in WORDED):
        s = score(spec, questions, heard, answers)
        if s:
            print(f"| {spec} | {s['math']} | {s['english']} | {s['math'] + s['english']} | {s['asked_again']} | {s['wrong']} |")

    other = [q for q in questions if q["id"] in wordings()]
    print(f"\nOnly the {len(other)} questions that hang on one word:\n\n| Input | Correct | Asked again | Wrong answer |\n"
          + "| --- " * 4 + "|")
    for spec in args.inputs:
        s = score(spec, variants(other, spec.split(":")[0]), heard, answers)
        if s:
            print(f"| {spec} | {s['english']} | {s['asked_again']} | {s['wrong']} |")


SCORED = ["typed", "vibration:small.en", "unvoiced:small.en", "unvoiced:turbo", "fuse:unvoiced:turbo:parakeet",
          "context:turbo", "slow:turbo", "twice:turbo", "g_2500_30:parakeet"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "limits")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("make", "hear"):
        s = sub.add_parser(name)
        s.add_argument("--conditions", nargs="+", default=ALL, choices=ALL, metavar="CONDITION")
        s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--asr", nargs="+", default=["small.en"], choices=RECOGNIZERS)
    s.add_argument("--models", type=Path, default=chain.RX_MODELS)
    s = sub.add_parser("answer")
    s.add_argument("inputs", nargs="*", default=SCORED)
    s.add_argument("--backend", default="ollama")
    s = sub.add_parser("report")
    s.add_argument("inputs", nargs="*", default=SCORED)
    args = p.parse_args()
    {"make": cmd_make, "hear": cmd_hear, "answer": cmd_answer, "report": cmd_report}[args.cmd](
        args, chain.load_questions(QUESTIONS))


if __name__ == "__main__":
    main()
