"""One conversational turn: ASR text -> cleanup -> LLM -> speech.

``Responder.handle`` is the single entry point used by every CLI command, and by a
future live mode in the receiver. Each call returns a ``Turn`` record with what was
heard, what was changed, what was said and how long each stage took, so that the
stage can be measured, not just demonstrated.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .commands import CommandSet
from .llm import SYSTEM_PROMPT, Backend, LLMError
from .mathsolve import CALC_RE, contradicts, numbers_in, run_calcs, solve_spoken
from .numwords import spell_out_numbers
from .speech import NullPlayer, PlaybackError, Player, Tts, play_tone, speak, text_for_speech
from .textclean import clean_asr_text, normalize_key

MISSED_REPLY = "Sorry, I didn't catch that."
NO_COMMAND_REPLY = "Sorry, that's not a command I know. Please try again."
LLM_DOWN_REPLY = "Sorry, the assistant is not available right now."
UNSURE_REPLY = "Please say that again."
CALC_FAILED_REPLY = "Sorry, I couldn't work that out."
MAX_CALC_ROUNDS = 3
# Below this confidence (invisirx/whisper_scored.py) the question is asked for again instead of answered.
# Chosen on simulated audio, see e2e/CONFIDENCE.md. Set it again once there are real recordings.
MIN_CONFIDENCE = 0.74
# Optional repair step: below this confidence, when the recognizer has other readings of the same audio, the AI
# model is first asked which request was meant. Chosen on simulated audio. Off by default: with the small local
# model it got more words right but not more answers, see e2e/ACCURACY.md.
REPAIR_BELOW = 0.97
MAX_REPAIR = 0.4     # share of the best reading's words that may change
REPAIR_PROMPT = """\
A speech recognizer heard one request to a study assistant and is unsure about the words. You get its readings, \
likeliest first. They all come from the same sounds. Write the request that was most likely said. Prefer a reading \
that makes sense as it is; change a word only if none does, and only to one that sounds alike. Never answer the \
request. Reply with only the request."""
# A repeat counts as one only this soon after being asked for; later it is a new question.
REPEAT_WINDOW_S = 60.0


@dataclass
class Turn:
    id: str
    time_utc: str
    input_text: str
    source: str | None
    clean: dict
    sent_to_llm: str | None
    reply_raw: str | None
    reply_spoken: str | None
    outcome: str            # answered | math_direct | dropped | no_command | unsure | llm_error
    llm: dict = field(default_factory=dict)
    calcs: list = field(default_factory=list)   # [[expression, result], ...] from the calculator step
    timing_s: dict = field(default_factory=dict)
    error: str | None = None
    readings: list[str] = field(default_factory=list)   # what the repair step chose from; clean.text holds its choice
    confidence: float | None = None   # how sure the recognizer was, 0 to 1; None: not measured
    played: bool | None = None   # False: the reply was made but the headphones did not get it; None: nothing to play

    def to_dict(self) -> dict:
        return asdict(self)


def describe_uncertainty(flags: list[str], loss_ratio: float | None, first_heard: str | None = None) -> str:
    parts = []
    if "very_short" in flags:
        parts.append("very short")
    if "collapsed_repeats" in flags:
        parts.append("recognizer repeated itself")
    if "audio_loss" in flags:
        parts.append(f"{100 * (loss_ratio or 0):.0f}% of the audio was lost" if loss_ratio else
                     "part of the audio was lost")
    if first_heard is not None:
        parts.append(f"unclear twice, the first time it was heard as {first_heard!r}")
    return ", ".join(parts) or "uncertain"


def distinct_readings(best: str, others: Sequence[str], most: int = 5) -> list[str]:
    """`best` and the other readings that differ in more than case, punctuation or how a number is written."""
    key = lambda t: normalize_key(spell_out_numbers(t)).replace("'", "")  # noqa: E731
    out, seen = [], set()
    for t in (best, *(clean_asr_text(o).text for o in others)):
        if t and key(t) not in seen:
            seen.add(key(t))
            out.append(t)
    return out[:most]


def plausible_repair(text: str, readings: list[str]) -> bool:
    """A repair may change a few words of the best reading, not write a new request or a new number."""
    def split(t):
        return normalize_key(spell_out_numbers(t)).split()
    new = split(text)
    best = split(readings[0])
    return bool(new) and edit_distance(best, new) <= max(2, MAX_REPAIR * len(best)) and \
        set(numbers_in(text)) <= {n for r in readings for n in numbers_in(r)}


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


class Responder:
    def __init__(self, backend: Backend, tts: Tts | None = None, player: Player | None = None,
                 commands: CommandSet | None = None, commands_only: bool = False,
                 system_prompt: str = SYSTEM_PROMPT, max_history_turns: int = 6,
                 on_drop: str = "say", log_path: Path | None = None, discreet: bool = True,
                 volume: float = 0.6, direct_math: bool = True, calculator: bool = True,
                 min_confidence: float = MIN_CONFIDENCE, repair_below: float = 0.0):
        if commands_only and commands is None:
            raise ValueError("commands_only needs a command list")
        self.backend, self.tts, self.player = backend, tts, player or NullPlayer()
        self.commands, self.commands_only = commands, commands_only
        self.system_prompt, self.max_history_turns = system_prompt, max_history_turns
        self.on_drop, self.log_path = on_drop, Path(log_path) if log_path else None
        self.discreet, self.volume = discreet, volume
        self.direct_math, self.calculator = direct_math, calculator
        self.min_confidence = min_confidence   # 0 answers every transcript, however unsure
        self.repair_below = repair_below       # 0, the default, never repairs
        self.history: list[dict] = []
        self._asked_again: tuple[str, float] | None = None   # what was heard when a repeat was asked for, and when

    def reset(self) -> None:
        self.history.clear()
        self._asked_again = None

    def _repair(self, readings: list[str]) -> str:
        """The request most likely said, going by all readings. The best reading if that fails."""
        listed = "\n".join(f"{i}. {t}" for i, t in enumerate(readings, 1))
        try:
            lines = (self.backend.chat(REPAIR_PROMPT, [{"role": "user", "content": listed}]).text or "").strip()
        except LLMError:
            return readings[0]        # answering will fail too, and says so
        text = clean_asr_text(lines.splitlines()[0]).text if lines else ""
        return text if plausible_repair(text, readings) else readings[0]

    def _cue(self, kind: str, words: str, timing: dict) -> str | None:
        """Discreet mode plays a soft tone for 'missed' and 'error'; otherwise says the words."""
        if self.discreet:
            if self.tts is not None:
                self._spoke = True
                try:
                    play_tone(kind, self.player, self.tts.sample_rate, self.volume)
                except PlaybackError as e:
                    self._playback_error = str(e)
            return f"(tone: {kind})"
        return self._say(words, timing)

    def _chat_with_calculator(self, convo: list[dict], turn: Turn) -> object:
        """LLM call; while the reply asks for CALC lines, evaluate them and ask again."""
        r = self.backend.chat(self.system_prompt, convo)
        rounds = 0
        while self.calculator and CALC_RE.search(r.text or "") and rounds < MAX_CALC_ROUNDS:
            results = run_calcs(r.text, [v for _, v in turn.calcs])
            turn.calcs += [list(x) for x in results]
            convo = [*convo, {"role": "assistant", "content": r.text},
                     {"role": "user", "content": "\n".join(f"RESULT: {e} = {v}" for e, v in results)
                      + "\nNow give the final spoken answer."}]
            r = self.backend.chat(self.system_prompt, convo)
            rounds += 1
        if CALC_RE.search(r.text or ""):
            # Still asking for a calculation: never speak a CALC line.
            left = CALC_RE.sub("", r.text).strip()
            r.text = left or CALC_FAILED_REPLY
        elif contradicts(r.text, [v for _, v in turn.calcs]):
            # Small models sometimes get the right RESULT and then say another number.
            turn.llm["contradicted_calculator"] = r.text
            r = self.backend.chat(self.system_prompt, [
                *convo, {"role": "assistant", "content": r.text},
                {"role": "user", "content": "That does not match the RESULT lines. Give the final spoken answer "
                                            "again, using the RESULT value exactly, in digits."}])
            if CALC_RE.search(r.text or "") or contradicts(r.text, [v for _, v in turn.calcs]):
                r.text = f"The calculator says {turn.calcs[-1][1]}."
        turn.llm["calc_rounds"] = rounds
        return r

    def _say(self, text: str, timing: dict) -> str | None:
        if not text or self.tts is None:
            return None
        self._spoke = True
        try:
            st = speak(self.tts, text, self.player, self.volume)
        except PlaybackError as e:
            self._playback_error = str(e)
            return text
        timing.update(tts_first_sentence=st.first_chunk_ready_s, tts_total=st.synth_total_s,
                      audio=st.audio_s, sentences=st.sentences)
        fa = getattr(self.player, "first_audio_at", None)
        if fa:
            timing["first_audio_abs"] = fa
        return text

    def handle(self, text: str, loss_ratio: float | None = None, reliable: bool | None = None,
               source: str | None = None, confidence: float | None = None, quiet_drop: bool = False,
               others: Sequence[str] = ()) -> Turn:
        """quiet_drop: stay silent when there is nothing to answer. For hands-free listening, where a
        noise can look like a question and nobody is waiting for a reply.
        others: further readings of the same audio from the recognizer's beam search, likeliest first."""
        self._playback_error: str | None = None
        self._spoke = False
        turn = self._handle(text, loss_ratio, reliable, source, confidence, quiet_drop, others)
        if self._spoke:
            turn.played = self._playback_error is None
        if self._playback_error:
            turn.error = "; ".join(x for x in (turn.error, f"reply not played: {self._playback_error}") if x)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"responder_version": __version__, **turn.to_dict()}) + "\n")
        return turn

    def _handle(self, text: str, loss_ratio: float | None = None, reliable: bool | None = None,
                source: str | None = None, confidence: float | None = None, quiet_drop: bool = False,
               others: Sequence[str] = ()) -> Turn:
        t0 = time.perf_counter()
        timing: dict = {}
        c = clean_asr_text(text, loss_ratio=loss_ratio, reliable=reliable)
        if c.action == "respond" and self.commands is not None:
            m = self.commands.snap(c.text)
            if m:
                c.snapped_from, c.text = c.text, m.command
                c.flags.append(f"snapped:{m.score:.2f}")
                # A clear command match settles short or looped text; only real audio loss
                # with an imperfect match stays uncertain.
                c.low_confidence = "audio_loss" in c.flags and m.score < 0.999
            elif self.commands_only:
                c.action = "no_command"
        first_heard = None
        if c.action == "respond":
            asked, self._asked_again = self._asked_again, None
            if confidence is not None and confidence < self.min_confidence and c.snapped_from is None:
                c.flags.append(f"unsure:{confidence:.2f}")
                if asked is None or time.monotonic() - asked[1] > REPEAT_WINDOW_S:
                    c.action = "unsure"
                    self._asked_again = c.text, time.monotonic()
                else:
                    # Unclear twice: do not ask forever. The LLM gets both versions and may still ask.
                    c.low_confidence, first_heard = True, asked[0]
        timing["clean"] = time.perf_counter() - t0

        turn = Turn(id=uuid.uuid4().hex[:12], time_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    input_text=text, source=source, confidence=confidence, clean=c.to_dict(), sent_to_llm=None, reply_raw=None,
                    reply_spoken=None, outcome="answered",
                    llm={"backend": self.backend.name, "model": self.backend.model,
                         "leaves_laptop": self.backend.leaves_laptop})

        sm = None
        direct = c.action == "respond" and self.direct_math and not c.low_confidence
        if direct:
            sm = solve_spoken(c.text)
        if sm is None and c.action == "respond" and c.snapped_from is None and not c.low_confidence \
                and confidence is not None and confidence < self.repair_below:
            readings = distinct_readings(c.text, others)
            if len(readings) > 1:
                turn.readings = readings
                t1 = time.perf_counter()
                c.text = self._repair(readings)
                timing["repair"] = time.perf_counter() - t1
                if direct:
                    sm = solve_spoken(c.text)
        if c.action == "drop":
            turn.outcome = "dropped"
            if self.on_drop == "say" and "empty" not in c.flags and not quiet_drop:
                turn.reply_spoken = self._cue("missed", MISSED_REPLY, timing)
        elif c.action == "unsure":
            turn.outcome = "unsure"
            turn.reply_spoken = self._cue("missed", UNSURE_REPLY, timing)
        elif c.action == "no_command":
            turn.outcome = "no_command"
            turn.reply_spoken = self._cue("missed", NO_COMMAND_REPLY, timing)
        elif sm is not None:
            # Plain spoken arithmetic: exact, instant, no LLM.
            turn.outcome = "math_direct"
            turn.calcs = [[sm.expression, str(sm.value)]]
            turn.reply_raw = sm.answer
            self.history += [{"role": "user", "content": c.text}, {"role": "assistant", "content": sm.answer}]
            self.history = self.history[-2 * self.max_history_turns:] if self.max_history_turns else []
            turn.reply_spoken = self._say(sm.answer, timing)
        else:
            msg = c.text
            if c.low_confidence:
                msg = f"[low-confidence transcript: {describe_uncertainty(c.flags, loss_ratio, first_heard)}]\n{c.text}"
            turn.sent_to_llm = msg
            convo = [*self.history, {"role": "user", "content": msg}]
            t1 = time.perf_counter()
            try:
                r = self._chat_with_calculator(convo, turn)
            except LLMError as e:
                timing["llm"] = time.perf_counter() - t1
                turn.outcome, turn.error = "llm_error", str(e)
                turn.reply_spoken = self._cue("error", LLM_DOWN_REPLY, timing)
            else:
                timing["llm"] = time.perf_counter() - t1
                turn.reply_raw = r.text
                turn.llm.update(model=r.model, answered_by=r.backend, stop_reason=r.stop_reason, usage=r.usage)
                spoken = text_for_speech(r.text) or MISSED_REPLY
                self.history += [{"role": "user", "content": msg}, {"role": "assistant", "content": spoken}]
                self.history = self.history[-2 * self.max_history_turns:] if self.max_history_turns else []
                turn.reply_spoken = self._say(spoken, timing)

        fa = timing.pop("first_audio_abs", None)
        if fa:
            timing["to_first_audio"] = fa - t0
        elif "tts_first_sentence" in timing:
            # Without a real-time player: when the first sentence was ready to play.
            timing["to_first_audio"] = timing["clean"] + timing.get("llm", 0) + timing["tts_first_sentence"]
        timing["total"] = time.perf_counter() - t0
        turn.timing_s = {k: round(v, 4) if isinstance(v, float) else v for k, v in timing.items()}
        return turn
