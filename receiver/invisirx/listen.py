"""Hands-free listening: stream all the time, cut out each question, transcribe it, save it.

Nothing is written to disk except questions that have words in them. Each one becomes a WAV and a JSON
file with its transcript, in the form `invisitalk follow` answers. The JSON appears only when it is
complete, so the answering side never sees half a question.

With a start phrase, only questions that begin with it are kept, so that talking to someone is not answered.
The phrase may also be said alone, with the question after a pause. What does not begin with it is
forgotten: no file, and its words are never written out.

A dropped link does not end listening. The missing time is filled with silence and counted as lost, so a
question that survives a short drop is marked unreliable, and one that does not is closed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from . import __version__
from .link import AuthenticationRequired
from .protocol import SAMPLE_RATE_HZ, pv
from .record import RecordOptions, SecurityPolicyError, open_secure, software_metadata
from .session import write_wav
from .vad import Endpointer, EndpointSettings, Question

log = logging.getLogger(__name__)
UNRELIABLE_LOSS = 0.05     # same rule as `record --transcribe`
STALL_S = 0.5              # with no packets for the end pause plus this, a question is closed
AUTH_TRIES = 3             # a device that keeps refusing the bond needs the person, not more tries
START_PHRASE = "Hello computer"
PHRASE_CUTOFF = -5.0       # see ScoredWhisper.transcribe_after; chosen for START_PHRASE in e2e/HANDS_FREE.md
AFTER_PHRASE_S = 8.0       # after the phrase alone, a question may start within this time
REPEAT_S = 60.0            # and after being asked to repeat, within this (responder: REPEAT_WINDOW_S)
# What Whisper writes for sounds that are not speech: "[knocking]", "(buzzing)", "*sighs*", music notes.
_SOUND_RE = re.compile(r"\[[^\]]*\]?|\([^)]*\)?|\*[^*]*\*?|[♪♫]")


def has_words(text: str) -> bool:
    return any(c.isalnum() for c in _SOUND_RE.sub(" ", text))


@dataclass
class ListenOptions:
    out_dir: Path = Path("recordings")
    min_security: int = 2
    pair_if_needed: bool = True
    reconnect: bool = True
    retry_delays_s: tuple[float, ...] = (0.5, 1, 2, 4, 8, 15, 30)   # the last one repeats
    endpoint: EndpointSettings = field(default_factory=EndpointSettings)
    start_phrase: str | None = None      # None: every question counts
    phrase_cutoff: float = PHRASE_CUTOFF

    def __post_init__(self):
        if self.start_phrase is not None and not has_words(self.start_phrase):
            raise ValueError("the start phrase needs at least one word")


@dataclass
class Heard:
    question: Question
    lost: int                  # samples of it that never arrived
    ended_at: float            # wall clock


class PhraseGate:
    """Lets a question through if it begins with the start phrase, or if one is already expected."""

    def __init__(self, whisper, phrase: str, cutoff: float):
        self.whisper, self.phrase, self.cutoff = whisper, phrase, cutoff
        self._until = -1               # sample up to which a question may start without the phrase
        self._last: tuple[Path, float] | None = None

    def hear(self, h: Heard):
        """(transcript or None, "question" | "phrase only" | "no phrase")"""
        q = h.question
        fit, scored = self.whisper.transcribe_after(q.audio, self.phrase, self.cutoff)
        if scored is not None:
            if has_words(scored.text):
                self._until = -1
                return scored, "question"
            self._until = q.start + len(q.audio) + int(AFTER_PHRASE_S * SAMPLE_RATE_HZ)
            return None, "phrase only"
        if q.start <= self._until or self._repeat_wanted(h):
            scored = self.whisper.transcribe_scored(q.audio)
            if has_words(scored.text):     # a cough does not use up the turn
                self._until, self._last = -1, None
                return scored, "question"
        return None, "no phrase"

    def saved(self, wav: Path, h: Heard) -> None:
        self._last = wav.with_suffix(".json"), h.ended_at

    def _repeat_wanted(self, h: Heard) -> bool:
        """Did the answering side ask to hear the last question again?"""
        if self._last is None or h.ended_at - self._last[1] > REPEAT_S:
            return False
        try:
            return json.loads(self._last[0].read_text()).get("response", {}).get("outcome") == "unsure"
        except (OSError, ValueError):
            return False


class Ears:
    """Packets in, questions out. Holds one timeline across reconnects."""

    def __init__(self, vad, settings: EndpointSettings, on_question: Callable[[Heard], None],
                 clock: Callable[[], float] = time.monotonic):
        self.ep = Endpointer(vad, settings)
        self._emit, self._clock = on_question, clock
        self._asm: pv.StreamAssembler | None = None
        self._lost: list[tuple[int, int]] = []        # (start, length) on the timeline
        self.last_packet = clock()

    def begin_stream(self) -> None:
        """Call on every subscribe. Time spent without a link counts as lost audio."""
        away = self._clock() - self.last_packet
        if self.ep.active and self._asm is not None:
            self._silence(int(min(away, self.ep.s.end_silence_s) * SAMPLE_RATE_HZ))
        self._asm = pv.StreamAssembler()
        self.last_packet = self._clock()

    def feed(self, data: bytes) -> None:
        if self._asm is None:
            self.begin_stream()
        self.last_packet = self._clock()
        before = self._asm.stats.lost_samples
        self._asm.feed(bytes(data))
        x = self._asm.drain()[2]
        hole = self._asm.stats.lost_samples - before   # the assembler puts the zeros in front
        if hole:
            self._lost.append((self.ep.position, hole))
        if len(x):
            self._out(self.ep.feed(x))

    def check_stall(self) -> None:
        if self.ep.active and self._clock() - self.last_packet > self.ep.s.end_silence_s + STALL_S:
            self._out(self.ep.finish("link_lost"))

    def finish(self) -> None:
        self._out(self.ep.finish())

    def _silence(self, n: int) -> None:
        self._lost.append((self.ep.position, n))
        self._out(self.ep.feed(np.zeros(n, np.int16)))

    def _out(self, questions: list[Question]) -> None:
        for q in questions:
            a, b = q.start, q.start + len(q.audio)
            lost = sum(max(0, min(b, s + n) - max(a, s)) for s, n in self._lost)
            self._emit(Heard(q, lost, time.time()))
        if not self.ep.active:
            keep = self.ep.position - 2 * SAMPLE_RATE_HZ
            self._lost = [(s, n) for s, n in self._lost if s + n > keep]


def save_question(h: Heard, scored, whisper, out_dir: Path, stem: str, meta: dict) -> Path:
    """WAV first, then the JSON in one step (written aside and renamed)."""
    q, n = h.question, len(h.question.audio)
    loss = h.lost / n
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"{stem}.wav"
    write_wav(wav, q.audio)
    transcript = None
    if scored is not None:
        transcript = {"model": whisper.model, "model_sha256": whisper.model_sha256, "text": scored.text,
                      "engine": whisper.engine, "loss_ratio": loss, "reliable": loss <= UNRELIABLE_LOSS,
                      "unreliable_above_loss": UNRELIABLE_LOSS}
        if scored.confidence is not None:
            transcript.update(confidence=round(scored.confidence, 4), confidence_tokens=scored.tokens)
        if scored.others:
            transcript["others"] = list(scored.others)
    side = {
        "receiver_version": __version__,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(h.ended_at - n / SAMPLE_RATE_HZ)),
        "duration_s": n / SAMPLE_RATE_HZ,
        "lost_samples": h.lost,
        "loss_ratio": loss,
        "wav": wav.name,
        "recording": {"name": stem, "segment": 0, "segments": 1},
        "hands_free": {"start_sample": q.start, "speech_s": round(q.speech_s, 3), "ended_by": q.ended_by},
        **meta,
    }
    if transcript is not None:
        side["transcript"] = transcript
    tmp = wav.with_suffix(".json.part")
    tmp.write_text(json.dumps(side, indent=2, default=str))
    tmp.replace(wav.with_suffix(".json"))
    return wav


async def listen(link, vad, whisper, opts: ListenOptions, stop: asyncio.Event | None = None,
                 until: Awaitable | None = None, say: Callable[[str], None] = print,
                 extra_meta: dict | None = None) -> list[Path]:
    """Listen until `stop` is set or `until` completes. Returns the WAVs of the questions heard."""
    stop = stop or asyncio.Event()
    lost_link = asyncio.Event()
    link.on_disconnect = lost_link.set
    queue: asyncio.Queue[Heard | None] = asyncio.Queue()
    ears = Ears(vad, opts.endpoint, queue.put_nowait)
    ro = RecordOptions(min_security=opts.min_security, pair_if_needed=opts.pair_if_needed)
    wavs: list[Path] = []
    session = time.strftime("ask_%Y%m%d-%H%M%SZ", time.gmtime())

    async def connect() -> object:
        info = await open_secure(link, ro, say)
        ears.begin_stream()     # the firmware starts a new stream on every subscribe
        await link.start_audio(ears.feed)
        return info

    async def reconnect() -> bool:
        tries = refused = 0
        while not stop.is_set():
            lost_link.clear()
            try:
                await connect()
                return True
            except Exception as e:  # noqa: BLE001 - any failure is retried
                refused = refused + 1 if isinstance(e, (AuthenticationRequired, SecurityPolicyError)) else 0
                if refused >= AUTH_TRIES:
                    raise
                log.warning("reconnect failed: %s", e)
            delay = opts.retry_delays_s[min(tries, len(opts.retry_delays_s) - 1)]
            tries += 1
            try:
                await asyncio.wait_for(stop.wait(), delay)
            except asyncio.TimeoutError:
                pass
        return False

    async def watch_stalls():
        while True:
            await asyncio.sleep(0.1)
            ears.check_stall()

    async def transcribe(meta: dict):
        # In a thread, so packets keep arriving while Whisper works.
        n = 0
        gate = PhraseGate(whisper, opts.start_phrase, opts.phrase_cutoff) if opts.start_phrase else None
        while (h := await queue.get()) is not None:
            scored = None
            try:
                if gate:
                    scored, what = await asyncio.to_thread(gate.hear, h)
                    if what != "question":
                        say("Start phrase heard, waiting for the question." if what == "phrase only"
                            else "Ignored something without the start phrase.")
                        continue
                else:
                    scored = await asyncio.to_thread(whisper.transcribe_scored, h.question.audio)
            except Exception as e:  # noqa: BLE001 - one bad question must not end listening
                say(f"Could not transcribe a question ({type(e).__name__}: {e}); "
                    + ("it was not kept." if gate else "its audio is saved."))
                if gate:
                    continue
            if scored is not None and not has_words(scored.text):
                log.info("not speech: %s", scored.text)
                continue
            n += 1
            try:
                wav = save_question(h, scored, whisper, Path(opts.out_dir), f"{session}_{n:03d}", meta)
            except OSError as e:
                say(f"Could not save a question: {e}")
                continue
            wavs.append(wav)
            if gate:
                gate.saved(wav, h)
            if scored is not None:
                sure = f"  [confidence {scored.confidence:.2f}]" if scored.confidence is not None else ""
                say(f"{wav.name}: {scored.text}{sure}")

    until_task = asyncio.ensure_future(until) if until is not None else None
    tasks: list[asyncio.Task] = [until_task] if until_task else []
    try:
        info = await connect()
        meta = {"software": software_metadata(), "device_info": asdict(info),
                "endpoint_settings": asdict(opts.endpoint), **(extra_meta or {})}
        writer = asyncio.create_task(transcribe(meta))
        tasks += [writer, asyncio.create_task(watch_stalls())]
        say(f"Listening. Begin each question with \"{opts.start_phrase}\"; Ctrl-C to stop." if opts.start_phrase
            else "Listening. Ask whenever you like; Ctrl-C to stop.")
        try:
            while not stop.is_set() and not (until_task and until_task.done()):
                if lost_link.is_set():
                    if not opts.reconnect:
                        say("Device disconnected; stopping.")
                        break
                    say("Device disconnected; reconnecting.")
                    if not await reconnect():
                        break
                await asyncio.sleep(0.05)
        finally:
            ears.finish()
            queue.put_nowait(None)
        await writer      # what was already asked still gets transcribed
        return wavs
    finally:
        for t in tasks:
            t.cancel()
