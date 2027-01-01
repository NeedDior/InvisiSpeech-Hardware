"""Command line: python -m invisitalk <command> --help"""

from __future__ import annotations

import argparse
import calendar
import re
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .commands import CommandSet
from .metrics import wer as _wer
from .llm import (BACKENDS, CLAUDE_DEFAULT_MODEL, GPT_DEFAULT_MODEL, CloudNotAllowed, LLMError,
                  cloud_allowed, make_backend)
from .pipeline import MIN_CONFIDENCE, REPAIR_BELOW, Responder, Turn
from .textclean import clean_asr_text
from .speech import (DEFAULT_SPEAKER, DEFAULT_VOICE, NullPlayer, SoundDevicePlayer, Tts, WavPlayer,
                     list_output_devices, looks_like_loudspeaker, output_device_name, speak)


def _player(a, stem: str = "reply"):
    if getattr(a, "no_audio", False):
        return NullPlayer()
    if getattr(a, "out_wav", None):
        p = Path(a.out_wav)
        return WavPlayer(p if p.suffix == ".wav" else p / f"{stem}.wav")
    dev = a.device
    if dev is not None and dev.isdigit():
        dev = int(dev)
    player = SoundDevicePlayer(dev, allow_speakers=getattr(a, "allow_speakers", False))
    if not getattr(a, "allow_speakers", False):
        try:
            name = output_device_name(dev)
        except Exception:  # noqa: BLE001 - unknown device: let PortAudio report it on play
            name = ""
        if looks_like_loudspeaker(name):
            raise RuntimeError(f"the output device is {name!r}, which looks like a loudspeaker; replies "
                               "would be heard by people nearby. Connect headphones, choose them with "
                               "--device, or pass --allow-speakers")
    return player


def _tts(a) -> Tts | None:
    if getattr(a, "no_audio", False):
        return None
    return Tts(a.voice, Path(a.models) if a.models else None, speaker=a.speaker, speed=a.speed,
               deterministic=a.deterministic)


def _responder(a, player=None) -> Responder:
    kw = {"temperature": a.temperature, "max_tokens": a.max_tokens,
          "think": {"off": False, "on": True, "model": None}[a.think], "effort": a.effort}
    allow = cloud_allowed(a.allow_cloud)
    backend = make_backend(a.backend, model=a.llm_model, url=a.llm_url, allow_cloud=allow,
                           local_model=a.local_model, **kw)
    if a.backend == "auto" and not allow:
        print("NOTE: cloud not allowed, answering with the local model only "
              "(--allow-cloud or INVISITALK_ALLOW_CLOUD=1 to use GPT first).", file=sys.stderr)
    elif a.backend == "auto" and backend.name != "auto":
        print("NOTE: GPT unavailable (OPENAI_API_KEY or the openai package missing); local model only.",
              file=sys.stderr)
    if backend.leaves_laptop:
        print(f"NOTE: transcripts will be sent off this laptop ({backend.model}).", file=sys.stderr)
    cmds = CommandSet.from_file(Path(a.commands), a.command_threshold) if a.commands else None
    if not 0 <= a.ask_again_below <= 1:
        raise ValueError("--ask-again-below must be between 0 and 1")
    return Responder(backend, _tts(a), player or _player(a), commands=cmds, commands_only=a.commands_only,
                     max_history_turns=a.history, on_drop=a.on_drop,
                     log_path=Path(a.log) if a.log else None, discreet=not a.spoken_cues,
                     volume=getattr(a, "volume", 0.6), direct_math=not a.no_direct_math, calculator=not a.no_calculator,
                     min_confidence=a.ask_again_below, repair_below=REPAIR_BELOW if a.repair else 0.0)


def _print_turn(t: Turn, verbose: bool = False) -> None:
    c = t.clean
    heard = c["text"] if c["text"] == t.input_text else f"{t.input_text!r} -> {c['text']!r}"
    print(f"heard: {heard}" + (f"  [{', '.join(c['flags'])}]" if c["flags"] else ""))
    if t.error:
        print(f"error: {t.error}", file=sys.stderr)
    if t.reply_spoken or t.reply_raw:
        print(f"reply: {t.reply_spoken or t.reply_raw}")
    elif t.outcome == "dropped":
        print("reply: (none, nothing to answer)")
    tm = t.timing_s
    bits = [f"{k} {tm[k]:.2f}s" for k in ("llm", "tts_first_sentence", "to_first_audio") if k in tm]
    if bits:
        print("time:  " + ", ".join(bits))
    if verbose:
        print(json.dumps(t.to_dict(), indent=2))


def cmd_say(a) -> int:
    tts = _tts(a)
    st = speak(tts, " ".join(a.text), _player(a, "say"), a.volume)
    print(f"{tts.info.name} speaker {tts.speaker}: first sentence ready in {st.first_chunk_ready_s:.2f}s, "
          f"{st.audio_s:.1f}s of audio")
    return 0


def cmd_ask(a) -> int:
    r = _responder(a)
    t = r.handle(" ".join(a.text), loss_ratio=a.loss_ratio, confidence=a.confidence, source="cli")
    _print_turn(t, a.verbose)
    return 1 if t.outcome == "llm_error" else 0


def cmd_chat(a) -> int:
    r = _responder(a)
    print("Type what the recognizer heard; empty line or Ctrl-D to quit, /reset clears the history.")
    n = 0
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line.strip():
            return 0
        if line.strip() == "/reset":
            r.reset()
            continue
        if isinstance(r.player, WavPlayer):
            r.player.path = r.player.path.with_name(f"reply_{n:03d}.wav")
        n += 1
        _print_turn(r.handle(line, source="chat"), a.verbose)


def _sidecar_input(meta: dict):
    tr = meta.get("transcript") or {}
    text = tr.get("text")
    loss = meta.get("loss_ratio", tr.get("loss_ratio"))
    return text, loss, tr.get("reliable")


def _parts(side: Path, meta: dict) -> list[Path]:
    """Every sidecar of the recording `side` belongs to: a link drop splits one question into several."""
    rec = meta.get("recording") or {}
    n = rec.get("segments", 1)
    return [side.with_name(f"{rec['name']}_seg{i}.json") for i in range(n)] if n > 1 else [side]


def _joined_confidence(metas: list[dict]) -> float | None:
    """Confidence over every token of a request, or None if any part has none (older transcripts)."""
    parts = [((m.get("transcript") or {}).get("confidence"), (m.get("transcript") or {}).get("confidence_tokens", 1))
             for m in metas]
    if not parts or any(c is None for c, _ in parts):
        return None
    if any(c <= 0 for c, _ in parts):
        return 0.0
    return math.exp(sum(math.log(c) * n for c, n in parts) / sum(n for _, n in parts))


def _load_transcribed(paths: list[Path]) -> list[dict] | None:
    """The sidecars' contents, or None while any of them is missing, half written or not transcribed."""
    metas = []
    for p in paths:
        try:
            m = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        if _sidecar_input(m)[0] is None:
            return None
        metas.append(m)
    return metas


def _joined_input(metas: list[dict]) -> tuple[str, float | None, bool | None]:
    if len(metas) == 1:
        return _sidecar_input(metas[0])
    parts = [_sidecar_input(m) for m in metas]
    length = sum(m.get("duration_s") or 0 for m in metas)
    loss = sum((p[1] or 0) * (m.get("duration_s") or 0) for p, m in zip(parts, metas)) / length if length else None
    # What was mouthed while the link was down is missing and not in the loss figures.
    return " ".join(p[0].strip() for p in parts if p[0].strip()), loss, False


def _joined_recordings(recordings: list[list[dict]]) -> tuple[str, float | None, bool | None]:
    """One request from several recordings. Pieces that hold only silence or noise are left out."""
    inputs = [_joined_input(m) for m in recordings]
    if len(inputs) == 1:
        return inputs[0]
    kept = [(i, m) for i, m in zip(inputs, recordings) if clean_asr_text(i[0]).action != "drop"]
    if not kept:
        return inputs[0]
    weights = [sum(x.get("duration_s") or 0 for x in m) for _, m in kept]
    total = sum(weights)
    loss = sum((i[1] or 0) * w for (i, _), w in zip(kept, weights)) / total if total else None
    return " ".join(i[0].strip() for i, _ in kept), loss, False if any(i[2] is False for i, _ in kept) else None


def _respond_recording(r: Responder, sides: list[Path], a) -> Turn | None:
    return _respond_recordings(r, [sides], a)


def _respond_recordings(r: Responder, recordings: list[list[Path]], a) -> Turn | None:
    """Answer one request made of one or more recordings, each with one or more sidecars."""
    loaded = [_load_transcribed(sides) for sides in recordings]
    sides = [s for rec in recordings for s in rec]
    if any(m is None for m in loaded):
        print(f"{', '.join(s.name for s in sides)}: no transcript yet (run `python -m invisirx transcribe` "
              "on the WAV)", file=sys.stderr)
        return None
    side = sides[0]
    text, loss, reliable = _joined_recordings(loaded)
    metas = [m for rec in loaded for m in rec]
    if isinstance(r.player, WavPlayer):
        r.player.path = Path(a.out_wav) / f"{side.stem}_reply.wav" if Path(a.out_wav).suffix != ".wav" \
            else r.player.path
    # Silent or noise-only pieces are left out of the text, so they do not count here either.
    spoken = [m for m in metas if clean_asr_text(_sidecar_input(m)[0]).action != "drop"]
    t = r.handle(text, loss_ratio=loss, reliable=reliable, confidence=_joined_confidence(spoken), source=str(side),
                 quiet_drop="hands_free" in metas[0],
                 # Readings of one piece cannot be combined with those of another.
                 others=(spoken[0].get("transcript") or {}).get("others", ()) if len(spoken) == 1 else ())
    for i, (s, meta) in enumerate(zip(sides, metas)):
        meta["response"] = {"responder_version": __version__, **t.to_dict()} if i == 0 else {"answered_in": side.name}
        s.write_text(json.dumps(meta, indent=2))
    print(f"--- {', '.join(s.name for s in sides)}")
    _print_turn(t, a.verbose)
    return t


def cmd_respond(a) -> int:
    r = _responder(a)
    done: set[Path] = set()
    for s in sorted(Path(p) for p in a.sidecars):
        if s in done:
            continue
        parts = _parts(s, json.loads(s.read_text()))
        done.update(parts)
        _respond_recording(r, parts, a)
    return 0


# A recording that shows no sign of life for this long is treated as abandoned, not as still running.
STALE_S = 60.0


@dataclass
class _Recording:
    sides: list[Path]
    start: float
    end: float
    complete: bool = False     # from `invisirx listen`, which waited for the end of the question itself


def _recording_times(sides: list[Path], metas: list[dict]) -> tuple[float, float]:
    """When it started, and when its transcript was ready.

    The pause counts from the transcript, not from the last sample: `record --transcribe` cannot start
    the next recording before that, so counting earlier would cut a question short on a slow computer.
    """
    end = max(s.stat().st_mtime for s in sides)
    try:
        start = float(calendar.timegm(time.strptime(metas[0]["started_utc"], "%Y-%m-%dT%H:%M:%SZ")))
    except (KeyError, TypeError, ValueError):
        start = end - sum(m.get("duration_s") or 0 for m in metas)
    return min(start, end), end


def _scan(folder: Path, seen: set[Path], started: float) -> tuple[list[_Recording], bool]:
    """(unanswered recordings in the order they were made, True if one is still running or being transcribed)."""
    now, busy, ready = time.time(), False, []
    for log in folder.glob("*.packets.bin"):
        stem = log.name.removesuffix(".packets.bin")
        if not any((folder / f"{stem}{x}.json").exists() for x in ("", "_seg0")):
            busy |= started - STALE_S < log.stat().st_mtime and now - log.stat().st_mtime < STALE_S
    done = set(seen)
    for s in sorted(folder.glob("*.json")):
        if s in done:
            continue
        age = now - s.stat().st_mtime
        try:
            meta = json.loads(s.read_text())
        except (json.JSONDecodeError, OSError):
            busy |= age < STALE_S    # still being written
            continue
        if "response" in meta:
            seen.add(s)
            continue
        parts = _parts(s, meta)
        done.update(parts)
        metas = _load_transcribed(parts)
        if metas is None or age < 0.5:
            busy |= age < STALE_S    # the WAV is saved; its transcript (or its other half) comes a moment later
            continue
        ready.append(_Recording(parts, *_recording_times(parts, metas), "hands_free" in metas[0]))
    return sorted(ready, key=lambda x: (x.end, x.sides[0].name)), busy


def _next_request(ready: list[_Recording], busy: bool, pause: float, now: float) -> list[_Recording]:
    """The recordings of the oldest finished request, or [] while more of it may still come.

    Recordings belong together when the next one starts within `pause` seconds of the last one's end.
    """
    if not ready:
        return []
    if ready[0].complete:
        return ready[:1]
    n = 1
    while n < len(ready) and not ready[n].complete and pause > 0 and ready[n].start - ready[n - 1].end <= pause:
        n += 1
    if n == len(ready) and pause > 0 and (busy or now - ready[-1].end < pause):
        return []
    return ready[:n]


def cmd_follow(a) -> int:
    """Answer new transcripts that `invisirx listen` or `invisirx record --transcribe` writes into a folder.

    Pieces of one long question are joined: nothing is answered until --pause seconds pass
    without a new recording. Questions from `listen` are already whole and are answered at once.
    """
    if a.pause < 0:
        raise ValueError("--pause cannot be negative")
    r = _responder(a)
    folder = Path(a.folder)
    seen: set[Path] = set() if a.include_existing else set(folder.glob("*.json"))
    answered, started = 0, time.time()
    print(f"Watching {folder} for new transcripts, answering after a {a.pause:g} s pause (Ctrl-C to stop).")
    try:
        while True:
            ready, busy = _scan(folder, seen, started)
            request = _next_request(ready, busy, a.pause, time.time())
            if not request:
                time.sleep(a.poll)
                continue
            seen.update(s for rec in request for s in rec.sides)
            _respond_recordings(r, [rec.sides for rec in request], a)
            answered += 1
            if a.exit_after and answered >= a.exit_after:
                return 0
    except KeyboardInterrupt:
        return 0


def cmd_devices(a) -> int:
    for i, name, default in list_output_devices():
        print(f"{i:3d}  {name}{'   (default)' if default else ''}")
    return 0


# Scripted noisy-ASR inputs for `bench`: (what was meant, what the recognizer produced, loss).
BENCH_CASES = [
    ("what time is it", "what time is it", None),
    ("what is the weather tomorrow", "what is the whether tomorrow", None),
    ("set a timer for ten minutes", "set a timer for ten minutes set a timer for ten minutes", None),
    ("call my mother", "call my mother", 0.08),
    ("turn off the lights", "turn of the lights", None),
    ("I am thirsty", "i am thirsty [BLANK_AUDIO]", None),
    ("(silence)", "Thank you.", None),
    ("(silence)", "", None),
    ("help", "help", None),
    ("tell me a short joke", "tell me a sort joke", None),
    ("how far is the moon", "how far is the", 0.12),
    ("yes", "yes", None),
]




def cmd_bench(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    player = WavPlayer(out / "x.wav")
    a.no_audio = False
    r = _responder(a, player)
    whisper = None
    if a.whisper_check:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "receiver"))
        from invisirx.transcribe import WhisperTranscriber  # noqa: E402
        whisper = WhisperTranscriber(a.whisper_model, Path(a.whisper_models) if a.whisper_models else None)
    rows = []
    for i, (meant, heard, loss) in enumerate(BENCH_CASES):
        if a.independent:
            r.reset()
        player.path = out / f"turn_{i:02d}.wav"
        t = r.handle(heard, loss_ratio=loss, source="bench")
        row = {"meant": meant, "heard": heard, "loss": loss, **t.to_dict()}
        if whisper is not None and t.reply_spoken:
            import numpy as np
            from scipy import signal

            import wave
            with wave.open(str(player.path)) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
                fs = w.getframerate()
            g = np.gcd(fs, 16000)
            x16 = np.round(signal.resample_poly(x.astype(float), 16000 // g, fs // g)).astype(np.int16)
            back = whisper.transcribe(x16, 16000)
            row["whisper_back"] = back
            row["tts_wer"] = round(_wer(t.reply_spoken, back), 4)
        rows.append(row)
        _print_turn(t)
        if "tts_wer" in row:
            print(f"check: Whisper heard the reply as {row['whisper_back']!r} (WER {row['tts_wer']:.0%})")
    (out / "bench.json").write_text(json.dumps({"version": __version__, "backend": a.backend,
                                                "voice": a.voice, "speaker": a.speaker, "rows": rows}, indent=2))

    def stats(key):
        v = [x["timing_s"][key] for x in rows if key in x["timing_s"]]
        if not v:
            return "n/a"
        v.sort()
        return f"median {statistics.median(v):.2f}s, max {v[-1]:.2f}s (n={len(v)})"
    lines = [f"# bench ({a.backend}, {r.backend.model}, voice {a.voice} speaker {a.speaker})", "",
             f"- LLM: {stats('llm')}", f"- first sentence synthesized: {stats('tts_first_sentence')}",
             f"- input to first audio (no playback device): {stats('to_first_audio')}",
             f"- outcomes: " + ", ".join(f"{k} {sum(x['outcome'] == k for x in rows)}"
                                          for k in ("answered", "dropped", "no_command", "unsure", "llm_error"))]
    w = [x["tts_wer"] for x in rows if "tts_wer" in x]
    if w:
        lines.append(f"- TTS intelligibility, Whisper {a.whisper_model} on the replies: mean WER {statistics.mean(w):.1%}")
    (out / "bench.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def cmd_evalqa(a) -> int:
    from . import qa_eval

    a.no_audio = True
    r = _responder(a, NullPlayer())
    items = qa_eval.load(Path(a.set) if a.set else qa_eval.DEFAULT_SET)
    if a.only:
        items = [i for i in items if i["category"].startswith(a.only)]

    def show(row):
        mark = "ok " if row["correct"] else "BAD"
        print(f"{mark} {row['id']} {row['time_s']:5.2f}s  {row['prompt']!r} -> {row['reply']!r}")
    res = qa_eval.run(r, items, show)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    title = f"math and English eval: {a.backend} {r.backend.model}" + (
        "" if r.calculator else ", no calculator") + ("" if r.direct_math else ", no direct math")
    meta = {"version": __version__, "backend": a.backend, "model": r.backend.model,
            "calculator": r.calculator, "direct_math": r.direct_math}
    stem = a.name or f"qa_{a.backend}_{re.sub(r'[^A-Za-z0-9.]+', '-', r.backend.model)}"
    (out / f"{stem}.json").write_text(json.dumps({**meta, **res}, indent=2))
    md = qa_eval.markdown(res, title)
    (out / f"{stem}.md").write_text(md)
    print(md)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="invisitalk", description=f"InvisiSpeech response stage v{__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def voice_args(s):
        g = s.add_argument_group("speech output")
        g.add_argument("--voice", default=DEFAULT_VOICE, help=f"voice folder name or path (default {DEFAULT_VOICE})")
        g.add_argument("--models", help="voices folder (default: $INVISITALK_MODELS or responder/models)")
        g.add_argument("--speaker", type=int, default=DEFAULT_SPEAKER, help="speaker id for multi-speaker voices")
        g.add_argument("--speed", type=float, default=1.0)
        g.add_argument("--deterministic", action="store_true", help="noise scales 0: identical audio every run")
        g.add_argument("--device", help="output device index or name part (default: system output)")
        g.add_argument("--out-wav", help="write replies to WAV (file, or folder for several) instead of playing")
        g.add_argument("--volume", type=float, default=0.6, help="reply loudness 0..1 on top of system volume (default 0.6)")
        g.add_argument("--allow-speakers", action="store_true",
                       help="allow playing on a device that looks like a loudspeaker (not discreet)")

    def llm_args(s):
        g = s.add_argument_group("LLM")
        g.add_argument("--backend", choices=list(BACKENDS), default="auto",
                       help="auto (default): GPT, then the local model when offline; local only without --allow-cloud")
        g.add_argument("--llm-model", help=f"model name (gpt and auto default {GPT_DEFAULT_MODEL}, ollama default "
                                            f"qwen3.5:4b, claude default {CLAUDE_DEFAULT_MODEL})")
        g.add_argument("--local-model", help="local fallback model for --backend auto (default qwen3.5:4b)")
        g.add_argument("--llm-url", help="server URL (ollama http://127.0.0.1:11434, openai http://127.0.0.1:8080/v1)")
        g.add_argument("--allow-cloud", action="store_true",
                       help="allow sending transcripts off this laptop (gpt, claude, non-local URLs); "
                            "or set INVISITALK_ALLOW_CLOUD=1")
        g.add_argument("--temperature", type=float, default=0.0)
        g.add_argument("--max-tokens", type=int, default=200, help="reply length cap for local backends")
        g.add_argument("--effort", default="low", choices=["low", "medium", "high"],
                       help="gpt reasoning effort / claude effort (default low: fast, the calculator does arithmetic)")
        g.add_argument("--think", choices=["off", "on", "model"], default="off",
                       help="ollama thinking switch (off: fast; on: slower, can help hard word problems)")
        g.add_argument("--no-direct-math", action="store_true", help="send plain arithmetic to the LLM too")
        g.add_argument("--no-calculator", action="store_true", help="do not offer the LLM the CALC step")
        g.add_argument("--spoken-cues", action="store_true",
                       help="say 'Sorry, I didn't catch that' instead of a soft tone (less discreet)")
        g.add_argument("--ask-again-below", type=float, default=MIN_CONFIDENCE, metavar="C",
                       help="ask for a repeat when the recognizer was less sure than this, 0 to 1 "
                            f"(default {MIN_CONFIDENCE}; 0 turns it off)")
        g.add_argument("--repair", action="store_true",
                       help="first let the AI model choose between the recognizer's readings of an unsure question "
                            "(one more model call)")
        g.add_argument("--commands", help="command list file: snap close transcripts to these commands")
        g.add_argument("--command-threshold", type=float, default=0.75)
        g.add_argument("--commands-only", action="store_true", help="answer only transcripts that match a command")
        g.add_argument("--history", type=int, default=6, help="conversation turns kept as context")
        g.add_argument("--on-drop", choices=["say", "silent"], default="say",
                       help="what to do when the transcript is noise (default: say it was missed)")
        g.add_argument("--log", help="append every turn as JSON Lines here (contains transcripts)")
        g.add_argument("--no-audio", action="store_true", help="text only, no speech")
        g.add_argument("-v", "--verbose", action="store_true")

    s = sub.add_parser("say", help="speak text (TTS check)")
    s.add_argument("text", nargs="+")
    voice_args(s)
    s.set_defaults(fn=cmd_say)

    s = sub.add_parser("ask", help="one turn: text -> LLM -> speech")
    s.add_argument("text", nargs="+")
    s.add_argument("--loss-ratio", type=float, help="pretend this much audio was lost")
    s.add_argument("--confidence", type=float, help="pretend the recognizer was this sure, 0 to 1")
    llm_args(s)
    voice_args(s)
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("chat", help="type transcripts, hear replies (multi-turn)")
    llm_args(s)
    voice_args(s)
    s.set_defaults(fn=cmd_chat)

    s = sub.add_parser("respond", help="answer the transcripts in receiver JSON sidecars")
    s.add_argument("sidecars", nargs="+")
    llm_args(s)
    voice_args(s)
    s.set_defaults(fn=cmd_respond)

    s = sub.add_parser("follow", help="watch a recordings folder and answer each new transcript")
    s.add_argument("folder", nargs="?", default="recordings")
    s.add_argument("--poll", type=float, default=0.25)
    s.add_argument("--pause", type=float, default=3.0, metavar="S",
                   help="answer after this many seconds without a new recording; recordings closer together "
                        "than this are one question (default 3, 0 answers every recording by itself)")
    s.add_argument("--include-existing", action="store_true", help="also answer transcripts already there")
    s.add_argument("--exit-after", type=int, help="stop after answering this many questions")
    llm_args(s)
    voice_args(s)
    s.set_defaults(fn=cmd_follow)

    s = sub.add_parser("devices", help="list audio output devices")
    s.set_defaults(fn=cmd_devices)

    s = sub.add_parser("bench", help="scripted noisy transcripts: latency, outcomes, TTS intelligibility")
    s.add_argument("--out", default="bench_out")
    s.add_argument("--independent", action="store_true", help="clear the history before every case")
    s.add_argument("--whisper-check", action="store_true",
                   help="transcribe each spoken reply with the receiver's Whisper and report WER")
    s.add_argument("--whisper-model", default="base.en")
    s.add_argument("--whisper-models", help="Whisper models folder (default: receiver/models)")
    llm_args(s)
    voice_args(s)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("evalqa", help="math and English benchmark (accuracy, reply length, latency)")
    s.add_argument("--set", help="JSONL eval set (default eval/math_english_v1.jsonl)")
    s.add_argument("--only", help="category prefix, e.g. math or english_spelling")
    s.add_argument("--out", default="eval_out")
    s.add_argument("--name", help="output file stem")
    llm_args(s)
    s.set_defaults(fn=cmd_evalqa)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except CloudNotAllowed as e:
        print(f"Refusing: {e}", file=sys.stderr)
        return 3
    except (LLMError, RuntimeError, FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
