#!/usr/bin/env python3
"""Does Whisper's confidence tell misheard questions from good ones, and where should the cutoff be?

    python run_confidence.py hear tune      # the 68 questions of run_questions.py; the cutoff is chosen here
    python run_confidence.py hear check     # 120 other questions, six other voices; only scored
    python run_confidence.py report

`hear` sends each question through the vibration and no-voice models and the simulated link, then
transcribes it with the confidence engine. On `tune` it also runs the sherpa-onnx engine on the same
audio, to see whether changing the engine changes the text.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import chain
from invisitalk.metrics import wer
from invisitalk.pipeline import MIN_CONFIDENCE
from invisitalk.textclean import clean_asr_text

HERE = Path(__file__).resolve().parent
BAD_WER = 0.2          # "badly misheard": more than this share of the words is wrong
MODELS = ("base.en", "small.en")
CONDITIONS = ("vibration", "unvoiced")
_S: dict = {}


def questions(which: str) -> list[tuple[str, str, int]]:
    """(id, text, voice)."""
    if which == "tune":
        import run_questions
        qs = [(q["utt"], q["text"]) for q in run_questions.items("all") if "_c" not in q["utt"]]
        voices = chain.speakers()
    else:
        from invisirx.prompts import BUILTIN_DIR
        qs = []
        for name, n in (("math", 60), ("english", 60)):
            lines = [x.strip() for x in (BUILTIN_DIR / f"{name}.txt").read_text(encoding="utf-8").splitlines()]
            lines = [x for x in lines if x and not x.startswith("#")]
            pick = np.random.default_rng(7).permutation(len(lines))[:n]
            qs += [(f"{name}{i:03d}", lines[i]) for i in sorted(pick)]
        voices = [v for v in chain.speakers(12) if v not in chain.speakers()]
    return [(u, t, voices[i % len(voices)]) for i, (u, t) in enumerate(qs)]


def _hear_one(job):
    (utt, text, voice), cond, which, out = job
    from invisirx.session import read_wav
    from invisirx.whisper_scored import ScoredWhisper
    if not _S:
        _S["tts"] = chain.sim_models.make_tts(num_threads=1)
        _S["scored"] = {m: ScoredWhisper(m, chain.RX_MODELS, num_threads=1) for m in MODELS}
        if which == "tune":
            from invisirx.transcribe import WhisperTranscriber
            _S["plain"] = {m: WhisperTranscriber(m, chain.RX_MODELS, num_threads=1) for m in MODELS}
    speech = chain.sim_models.synthesize(_S["tts"], text, voice)
    res, _ = chain.receive(Path(out), f"{which}_{utt}_{cond}", packets=chain.firmware_packets(chain.sensor(speech, cond)))
    pcm, rate = read_wav(res.wavs[0])
    rows = []
    for m in MODELS:
        s = _S["scored"][m].transcribe_scored(pcm, rate)
        row = {"utt": utt, "condition": cond, "asr": m, "said": text, "heard": s.text, "wer": wer(text, s.text),
               "confidence": s.confidence, "tokens": s.tokens}
        if which == "tune":
            row["heard_sherpa"] = _S["plain"][m].transcribe(pcm, rate)
            row["wer_sherpa"] = wer(text, row["heard_sherpa"])
        rows.append(row)
    return rows


def cmd_hear(a):
    chain.build_harness()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(q, c, a.set, str(a.out / "rec")) for c in CONDITIONS for q in questions(a.set)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(_hear_one, jobs, chunksize=4) for r in part]
    (a.out / f"confidence_{a.set}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def cmd_report(a):
    for which in ("tune", "check"):
        rows = [json.loads(x) for x in (a.out / f"confidence_{which}.jsonl").read_text().splitlines()]
        print(f"\n## {which}\n\n| Whisper | Input | Word errors | Cutoff | Badly misheard, caught | Good, asked again "
              "| Word errors of what is answered | Caught before |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for m in MODELS:
            for cond in (*CONDITIONS, "both"):
                rs = [r for r in rows if r["asr"] == m and cond in (r["condition"], "both")]
                bad = np.array([r["wer"] > BAD_WER for r in rs])
                conf = np.array([r["confidence"] or 0 for r in rs])
                w = np.array([r["wer"] for r in rs])
                old = [clean_asr_text(r["heard"]) for r in rs]
                was = np.array([c.low_confidence or c.action == "drop" for c in old])
                for cut in sorted({*a.cutoffs, MIN_CONFIDENCE}) if cond == "both" else [MIN_CONFIDENCE]:
                    ask = conf < cut
                    kept = f"{w[~ask].mean():.1%}" if (~ask).any() else "-"
                    print(f"| {m} | {cond} | {w.mean():.1%} | {cut:.2f} | {(ask & bad).sum()}/{bad.sum()} | "
                          f"{(ask & ~bad).sum()}/{(~bad).sum()} | {kept} | {(was & bad).sum()}/{bad.sum()} |")
        if which == "tune":
            print()
            for m in MODELS:
                rs = [r for r in rows if r["asr"] == m]
                print(f"{m}: word errors {np.mean([r['wer'] for r in rs]):.1%} with the confidence engine, "
                      f"{np.mean([r['wer_sherpa'] for r in rs]):.1%} with sherpa-onnx, same text in "
                      f"{sum(r['heard'] == r['heard_sherpa'] for r in rs)}/{len(rs)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "confidence")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("hear")
    s.add_argument("set", choices=["tune", "check"])
    s.add_argument("--jobs", type=int, default=4)
    s.set_defaults(fn=cmd_hear)
    s = sub.add_parser("report")
    s.add_argument("--cutoffs", type=float, nargs="*", default=[0.7, 0.78, 0.82, 0.86])
    s.set_defaults(fn=cmd_report)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
