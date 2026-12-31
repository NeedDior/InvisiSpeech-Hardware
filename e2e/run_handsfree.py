#!/usr/bin/env python3
"""Hands-free listening on long simulated streams: does it find every question, and what else sets it off?

    python run_handsfree.py sweep           # settings, on the 68 questions of run_questions.py
    python run_handsfree.py hear tune       # the same streams with Whisper
    python run_handsfree.py hear check      # 120 other questions, other voices: scored once, with Whisper
    python run_handsfree.py phrase          # the start phrase: missed how often, heard by mistake how often
    python run_handsfree.py report

A stream holds eight questions, some with thinking pauses, and between them the disturbances of
disturb.py. It goes through the firmware core and the packet format, then into the receiver's
Endpointer packet by packet.
"""

from __future__ import annotations

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

import chain
import disturb
import run_confidence
from invisirx.listen import PHRASE_CUTOFF, START_PHRASE
from invisirx.vad import EndpointSettings, Endpointer, SileroVad
from invisitalk.metrics import wer
from invisitalk.pipeline import MIN_CONFIDENCE
from invisitalk.textclean import clean_asr_text

HERE = Path(__file__).resolve().parent
PER_STREAM = 8
SPEECH_RMS = 10 ** (chain.CONDITIONS["vibration"].pdm_rms_dbfs / 20) * 32768
LEVELS_DB = (-6, 0, 6)             # loudest moment of a disturbance against the speech level
CONDITIONS = ("vibration", "unvoiced")
MODELS = ("base.en", "small.en")
OUTCOMES = ("ignored", "asks again", "answers")
_S: dict = {}


def streams(which: str) -> list[list[tuple[str, str, int]]]:
    qs = run_confidence.questions(which)
    # The check set also has the ten long questions, said in pieces with pauses.
    if which == "check":
        long = [(q["id"], q["chunks"]) for q in chain.load_questions(HERE / "questions" / "long_v1.jsonl")]
        voice = qs[0][2]
        qs = qs + [(u, c, voice) for u, c in long]
    order = np.random.default_rng(3).permutation(len(qs))
    qs = [qs[i] for i in order]
    return [qs[i:i + PER_STREAM] for i in range(0, len(qs), PER_STREAM)]


def build(qs, cond: str, seed: int, gain_db: float = 0.0):
    """(8 kHz audio as the laptop decodes it, questions, disturbances), times in 8 kHz samples."""
    if "tts" not in _S:
        _S["tts"] = chain.sim_models.make_tts(num_threads=1)
    rng = np.random.default_rng([seed, CONDITIONS.index(cond)])
    fs, parts, t, said, events = chain.FS, [np.zeros(2 * chain.FS)], 2 * chain.FS, [], []
    kinds = list(disturb.KINDS)
    cfg = replace(chain.CONDITIONS[cond], snr_db=None)
    for k, (utt, text, voice) in enumerate(qs):
        pieces = text if isinstance(text, list) else [text]
        xs = []
        for i, p in enumerate(pieces):
            x = chain.synthesize(_S["tts"], p, voice)
            loud = np.flatnonzero(np.abs(x) > 0.02 * np.abs(x).max())
            xs += [x[loud[0]:loud[-1] + 1]] + ([np.zeros(int(rng.uniform(0.4, 1.2) * fs))] if i < len(pieces) - 1 else [])
        y = chain.channel.vibration_model(np.concatenate(xs), cfg, rng).astype(float)
        said.append({"utt": utt, "text": " ".join(pieces), "start": t // 2, "end": (t + len(y)) // 2,
                     "pieces": len(pieces)})
        parts.append(y)
        t += len(y)
        gap = np.zeros(int(rng.uniform(5.5, 8) * fs))
        kind, level = kinds[(seed + k) % len(kinds)], LEVELS_DB[(seed + k // 2) % 3]
        d = disturb.make(kind, rng, SPEECH_RMS * 10 ** (level / 20))[:len(gap) - int(1.3 * fs)]
        at = int(rng.uniform(0.5 * fs, len(gap) - len(d) - 0.7 * fs))
        gap[at:at + len(d)] += d
        events.append({"kind": kind, "level_db": level, "start": (t + at) // 2, "end": (t + at + len(d)) // 2})
        parts.append(gap)
        t += len(gap)
    y = np.concatenate(parts)
    y = y + rng.standard_normal(len(y)) * SPEECH_RMS / 10 ** (20 / 20)     # the sensor noise of sim/, 20 dB down
    pcm = np.clip(np.round(y * 10 ** (gain_db / 20)), -32768, 32767).astype(np.int16)
    asm = chain.pv.StreamAssembler()
    out = []
    for p in chain.firmware_packets(pcm):
        asm.feed(p)
        out.append(asm.drain()[2])
    return out, said, events


def run(chunks, settings) -> list:
    if "vad" not in _S:
        _S["vad"] = SileroVad(chain.RX_MODELS)
    _S["vad"].reset()
    ep = Endpointer(_S["vad"], settings)
    return [q for c in chunks for q in ep.feed(c)] + ep.finish()


def score(found, said, events) -> dict:
    """Which questions came out whole as one piece, and what each extra piece was."""
    spans = [(q.start, q.start + len(q.audio)) for q in found]
    over = lambda a, b: max(0, min(a[1], b[1]) - max(a[0], b[0]))  # noqa: E731
    whole, extra, used = {}, [], set()
    for i, s in enumerate(said):
        me = (s["start"], s["end"])
        hits = [j for j, sp in enumerate(spans) if over(me, sp) > 0]
        used |= set(hits)
        # The voice's own fade in and out is quiet, so 0.1 s may be missing at each side.
        ok = len(hits) == 1 and over(me, spans[hits[0]]) >= me[1] - me[0] - 1600
        alone = ok and sum(over((o["start"], o["end"]), spans[hits[0]]) > 0 for o in said) == 1
        whole[i] = hits[0] if alone else None
    for j, sp in enumerate(spans):
        if j not in used:
            ks = [e for e in events if over((e["start"], e["end"]), sp) > 0]
            extra.append((j, ks[0] if ks else None))
    return {"whole": whole, "extra": extra}


def cached(out: Path, which: str, qs, cond: str, seed: int):
    f = out / "streams" / f"{which}_{cond}_{seed}.pkl"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(build(qs, cond, seed)))
    return pickle.loads(f.read_bytes())


def _sweep_one(job):
    qs, cond, seed, grid, out = job
    chunks, said, events = cached(out, "tune", qs, cond, seed)
    rows = []
    for th, end, least in grid:
        r = score(run(chunks, EndpointSettings(th, end, least)), said, events)
        rows.append({"threshold": th, "end": end, "least": least, "condition": cond, "said": len(said),
                     "whole": sum(v is not None for v in r["whole"].values()), "extra": len(r["extra"])})
    return rows


def cmd_sweep(a):
    grid = list(product(a.thresholds, a.ends, a.least))
    jobs = [(qs, c, i, grid, a.out) for c in CONDITIONS for i, qs in enumerate(streams("tune"))]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(_sweep_one, jobs) for r in part]
    print("| Threshold | End pause | Least speech | Whole, vibration | Whole, no voice | False starts |\n" + "| --- " * 6 + "|")
    for g in grid:
        rs = [r for r in rows if (r["threshold"], r["end"], r["least"]) == g]
        cell = [f"{sum(r['whole'] for r in rs if r['condition'] == c)}/{sum(r['said'] for r in rs if r['condition'] == c)}"
                for c in CONDITIONS]
        print(f"| {g[0]} | {g[1]} s | {g[2]} s | {cell[0]} | {cell[1]} | {sum(r['extra'] for r in rs)}/{sum(r['said'] for r in rs)} |")


def _hear_one(job):
    which, qs, cond, seed, out = job
    from invisirx.whisper_scored import ScoredWhisper
    chunks, said, events = cached(out, which, qs, cond, seed)
    if "asr" not in _S:
        _S["asr"] = {m: ScoredWhisper(m, chain.RX_MODELS, num_threads=1) for m in MODELS}
    pcm = np.concatenate(chunks)
    found = run(chunks, EndpointSettings())
    r = score(found, said, events)
    rows = []

    def hear(kind, audio, **more):
        for m, w in _S["asr"].items():
            t = w.transcribe_scored(audio)
            rows.append({"kind": kind, "asr": m, "condition": cond, "seconds": round(len(audio) / 8000, 2),
                         "heard": t.text, "confidence": t.confidence, **more})
    for i, s in enumerate(said):
        ref = pcm[max(0, s["start"] - 2400):s["end"] + 2400]       # cut by hand at the true ends
        hear("by_hand", ref, utt=s["utt"], said=s["text"], pieces=s["pieces"])
        j = r["whole"][i]
        rows.append({"kind": "found", "condition": cond, "utt": s["utt"], "pieces": s["pieces"], "whole": j is not None})
        if j is not None:
            hear("hands_free", found[j].audio, utt=s["utt"], said=s["text"], pieces=s["pieces"])
    for e in events:
        rows.append({"kind": "event", "condition": cond, "what": e["kind"], "level_db": e["level_db"]})
    for j, e in r["extra"]:
        hear("false_start", found[j].audio, what=e and e["kind"], level_db=e and e["level_db"], speech_s=found[j].speech_s)
    return rows


def cmd_hear(a):
    jobs = [(a.set, qs, c, i, a.out) for c in CONDITIONS for i, qs in enumerate(streams(a.set))]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(_hear_one, jobs) for r in part]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"handsfree_{a.set}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


# Not questions, and close to the phrase on purpose.
NEAR = ["Hello, how was your weekend?", "My computer is slow today.", "Hello Peter, come in.", "The computer says no.",
        "Hello everyone, please sit down.", "Is the computer still on?", "Hello, is anyone home?", "I bought a new computer."]


def phrase_streams() -> list[list[tuple[str, str, int]]]:
    """The 120 questions of the check set begun with the phrase, talk without it, and the phrase alone."""
    qs = run_confidence.questions("check")
    voices = sorted({v for _, _, v in qs})
    items = [(f"ask:{u}", f"{START_PHRASE}, {t[0].lower() + t[1:]}", v) for u, t, v in qs]
    lines = (chain.ROOT / "receiver" / "prompts" / "sentences.txt").read_text(encoding="utf-8").splitlines()
    talk = [x.strip() for x in lines if x.strip() and not x.startswith("#")]
    items += [(f"talk:{i}", t, voices[i % len(voices)]) for i, t in enumerate(talk)]
    items += [(f"near:{i}", t, voices[i % len(voices)]) for i, t in enumerate(NEAR)]
    items += [(f"alone:{i}", f"{START_PHRASE}.", v) for i, v in enumerate(voices * 2)]
    items = [items[i] for i in np.random.default_rng(5).permutation(len(items))]
    return [items[i:i + PER_STREAM] for i in range(0, len(items), PER_STREAM)]


def _phrase_one(job):
    qs, cond, seed, out = job
    from invisirx.whisper_scored import ScoredWhisper
    chunks, said, events = cached(out, "phrase", qs, cond, 100 + seed)
    if "asr" not in _S:
        _S["asr"] = {m: ScoredWhisper(m, chain.RX_MODELS, num_threads=1) for m in MODELS}
    found = run(chunks, EndpointSettings())
    r = score(found, said, events)
    rows = []
    for m, w in _S["asr"].items():
        def one(j, **more):
            fit, t = w.transcribe_after(found[j].audio, START_PHRASE, PHRASE_CUTOFF)
            rows.append({"asr": m, "condition": cond, "fit": fit, "passed": t is not None,
                         "heard": t.text if t else None, "confidence": t.confidence if t else None, **more})
        for i, s in enumerate(said):
            kind, utt = s["utt"].split(":")
            text = s["text"].split(", ", 1)[1] if kind == "ask" else s["text"]
            if r["whole"][i] is None:
                rows.append({"asr": m, "condition": cond, "kind": kind, "utt": utt, "said": text, "passed": False, "fit": None})
            else:
                one(r["whole"][i], kind=kind, utt=utt, said=text)
        for j, e in r["extra"]:
            one(j, kind="noise", utt=e and e["kind"])
    return rows


def cmd_phrase(a):
    jobs = [(qs, c, i, a.out) for c in CONDITIONS for i, qs in enumerate(phrase_streams())]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for part in ex.map(_phrase_one, jobs) for r in part]
    (a.out / "handsfree_phrase.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def report_phrase(rows):
    print(f"\n## start phrase\n\n| Input | Whisper | Questions let through | Phrase alone noticed | Word errors of the question | "
          "Talk let through | Near-phrase talk let through | Noises let through |\n" + "| --- " * 8 + "|")
    for c, m in product(CONDITIONS, MODELS):
        n = {}
        for k in ("ask", "alone", "talk", "near", "noise"):
            rs = [r for r in rows if (r["condition"], r["asr"], r["kind"]) == (c, m, k)]
            n[k] = f"{sum(r['passed'] for r in rs)}/{len(rs)}"
            if k == "ask":
                e = np.mean([wer(r["said"], clean_asr_text(r["heard"]).text) for r in rs if r["passed"]])
        print(f"| {c} | {m} | {n['ask']} | {n['alone']} | {e:.1%} | {n['talk']} | {n['near']} | {n['noise']} |")


def outcome(r) -> str:
    """What the response stage does with a transcript when the earlier one was fine."""
    c = clean_asr_text(r["heard"])
    if c.action == "drop":
        return "ignored"
    return "asks again" if (r["confidence"] or 0) < MIN_CONFIDENCE else "answers"


def cmd_report(a):
    if (a.out / "handsfree_phrase.jsonl").exists():
        report_phrase([json.loads(x) for x in (a.out / "handsfree_phrase.jsonl").read_text().splitlines()])
    for which in ("tune", "check"):
        f = a.out / f"handsfree_{which}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        pick = lambda **k: [r for r in rows if all(r.get(x) == v for x, v in k.items())]  # noqa: E731
        print(f"\n## {which}\n\n| Input | Found whole | of these, with pauses | Whisper | Word errors, cut by hand | Word errors, hands-free |"
              "\n" + "| --- " * 6 + "|")
        for c in CONDITIONS:
            f_, l_ = pick(kind="found", condition=c), [r for r in pick(kind="found", condition=c) if r["pieces"] > 1]
            for m in MODELS:
                e = {k: np.mean([wer(r["said"], clean_asr_text(r["heard"]).text) for r in pick(kind=k, asr=m, condition=c)])
                     for k in ("by_hand", "hands_free")}
                print(f"| {c} | {sum(r['whole'] for r in f_)}/{len(f_)} | {sum(r['whole'] for r in l_)}/{len(l_)} | {m} | "
                      f"{e['by_hand']:.1%} | {e['hands_free']:.1%} |")
        print("\n| Disturbance | Times | Taken for a question | " + " | ".join(f"{m}: {o}" for m in MODELS for o in OUTCOMES)
              + " |\n" + "| --- " * (3 + 3 * len(MODELS)) + "|")
        for k in [*disturb.KINDS, None]:
            sel = {} if k is None else {"what": k}
            fs = {m: pick(kind="false_start", asr=m, **sel) for m in MODELS}
            cells = [str(sum(outcome(r) == o for r in fs[m])) for m in MODELS for o in OUTCOMES]
            print(f"| {k or 'all'} | {len(pick(kind='event', **sel))} | {len(fs[MODELS[0]])} | " + " | ".join(cells) + " |")
        print(f"\n{len(pick(kind='false_start', asr=MODELS[0], what=None))} false starts had no disturbance in them.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "handsfree")
    p.add_argument("--jobs", type=int, default=4)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5])
    s.add_argument("--ends", type=float, nargs="+", default=[0.8, 1.5])
    s.add_argument("--least", type=float, nargs="+", default=[0.1, 0.25, 0.4])
    s.set_defaults(fn=cmd_sweep)
    s = sub.add_parser("hear")
    s.add_argument("set", choices=["tune", "check"])
    s.set_defaults(fn=cmd_hear)
    s = sub.add_parser("phrase")
    s.set_defaults(fn=cmd_phrase)
    s = sub.add_parser("report")
    s.set_defaults(fn=cmd_report)
    a = p.parse_args()
    chain.build_harness()
    a.fn(a)


if __name__ == "__main__":
    main()
