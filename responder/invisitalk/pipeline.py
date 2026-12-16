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
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .commands import CommandSet
from .llm import SYSTEM_PROMPT, Backend, LLMError
from .speech import NullPlayer, Player, Tts, speak, text_for_speech
from .textclean import clean_asr_text

MISSED_REPLY = "Sorry, I didn't catch that."
NO_COMMAND_REPLY = "Sorry, that's not a command I know. Please try again."
LLM_DOWN_REPLY = "Sorry, the assistant is not available right now."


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
    outcome: str            # answered | dropped | no_command | llm_error
    llm: dict = field(default_factory=dict)
    timing_s: dict = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def describe_uncertainty(flags: list[str], loss_ratio: float | None) -> str:
    parts = []
    if "very_short" in flags:
        parts.append("very short")
    if "collapsed_repeats" in flags:
        parts.append("recognizer repeated itself")
    if "audio_loss" in flags:
        parts.append(f"{100 * (loss_ratio or 0):.0f}% of the audio was lost" if loss_ratio else
                     "part of the audio was lost")
    return ", ".join(parts) or "uncertain"


class Responder:
    def __init__(self, backend: Backend, tts: Tts | None = None, player: Player | None = None,
                 commands: CommandSet | None = None, commands_only: bool = False,
                 system_prompt: str = SYSTEM_PROMPT, max_history_turns: int = 6,
                 on_drop: str = "say", log_path: Path | None = None):
        if commands_only and commands is None:
            raise ValueError("commands_only needs a command list")
        self.backend, self.tts, self.player = backend, tts, player or NullPlayer()
        self.commands, self.commands_only = commands, commands_only
        self.system_prompt, self.max_history_turns = system_prompt, max_history_turns
        self.on_drop, self.log_path = on_drop, Path(log_path) if log_path else None
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history.clear()

    def _say(self, text: str, timing: dict) -> str | None:
        if not text or self.tts is None:
            return None
        st = speak(self.tts, text, self.player)
        timing.update(tts_first_sentence=st.first_chunk_ready_s, tts_total=st.synth_total_s,
                      audio=st.audio_s, sentences=st.sentences)
        fa = getattr(self.player, "first_audio_at", None)
        if fa:
            timing["first_audio_abs"] = fa
        return text

    def handle(self, text: str, loss_ratio: float | None = None, reliable: bool | None = None,
               source: str | None = None) -> Turn:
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
        timing["clean"] = time.perf_counter() - t0

        turn = Turn(id=uuid.uuid4().hex[:12], time_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    input_text=text, source=source, clean=c.to_dict(), sent_to_llm=None, reply_raw=None,
                    reply_spoken=None, outcome="answered",
                    llm={"backend": self.backend.name, "model": self.backend.model,
                         "leaves_laptop": self.backend.leaves_laptop})

        if c.action == "drop":
            turn.outcome = "dropped"
            if self.on_drop == "say" and "empty" not in c.flags:
                turn.reply_spoken = self._say(MISSED_REPLY, timing)
        elif c.action == "no_command":
            turn.outcome = "no_command"
            turn.reply_spoken = self._say(NO_COMMAND_REPLY, timing)
        else:
            msg = c.text
            if c.low_confidence:
                msg = f"[low-confidence transcript: {describe_uncertainty(c.flags, loss_ratio)}]\n{c.text}"
            turn.sent_to_llm = msg
            convo = [*self.history, {"role": "user", "content": msg}]
            t1 = time.perf_counter()
            try:
                r = self.backend.chat(self.system_prompt, convo)
            except LLMError as e:
                timing["llm"] = time.perf_counter() - t1
                turn.outcome, turn.error = "llm_error", str(e)
                turn.reply_spoken = self._say(LLM_DOWN_REPLY, timing)
            else:
                timing["llm"] = time.perf_counter() - t1
                turn.reply_raw = r.text
                turn.llm.update(model=r.model, stop_reason=r.stop_reason, usage=r.usage)
                spoken = text_for_speech(r.text) or MISSED_REPLY
                self.history += [{"role": "user", "content": msg}, {"role": "assistant", "content": spoken}]
                self.history = self.history[-2 * self.max_history_turns:]
                turn.reply_spoken = self._say(spoken, timing)

        fa = timing.pop("first_audio_abs", None)
        if fa:
            timing["to_first_audio"] = fa - t0
        elif "tts_first_sentence" in timing:
            # Without a real-time player: when the first sentence was ready to play.
            timing["to_first_audio"] = timing["clean"] + timing.get("llm", 0) + timing["tts_first_sentence"]
        timing["total"] = time.perf_counter() - t0
        turn.timing_s = {k: round(v, 4) if isinstance(v, float) else v for k, v in timing.items()}
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"responder_version": __version__, **turn.to_dict()}) + "\n")
        return turn
