"""Finds where each question starts and ends in a live 8 kHz stream.

`SileroVad` gives a speech probability for every 32 ms. `Endpointer` turns those into questions: speech
starts one, `end_silence_s` without speech ends it, and anything with too little speech in it (a click, a
swallow) is thrown away. It keeps only the audio it still needs, so it can run all day.

The speech model is Silero VAD v4 (MIT) as exported by k2-fsa, run with onnxruntime like whisper_scored.py.
It was trained on ordinary speech through the air. The settings below were chosen on simulated audio, see
e2e/HANDS_FREE.md, and must be checked again on real recordings.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import SAMPLE_RATE_HZ
from .transcribe import DEFAULT_MODELS

FRAME = 256                       # 8 kHz samples per decision (32 ms)
FRAME_S = FRAME / SAMPLE_RATE_HZ


class SileroVad:
    """Speech probability of consecutive 256-sample frames at 8 kHz."""

    def __init__(self, models_dir: Path | None = None):
        import onnxruntime as ort
        from scipy import signal

        path = Path(models_dir or DEFAULT_MODELS) / "silero-vad" / "silero_vad.onnx"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run receiver/fetch_models.sh vad")
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        self._net = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self._lfilter = signal.lfilter
        self._fir = 2 * signal.firwin(31, 0.5)      # the model wants 16 kHz: insert zeros, low-pass
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), np.float32)
        self._c = np.zeros((2, 1, 64), np.float32)
        self._zi = np.zeros(len(self._fir) - 1)

    def __call__(self, frame: np.ndarray) -> float:
        up = np.zeros(2 * FRAME)
        up[::2] = np.asarray(frame, np.float64) / 32768.0
        up, self._zi = self._lfilter(self._fir, 1.0, up, zi=self._zi)
        p, self._h, self._c = self._net.run(None, {"x": up.astype(np.float32)[None], "h": self._h, "c": self._c})
        return float(p[0, 0])


@dataclass(frozen=True)
class EndpointSettings:
    threshold: float = 0.5          # speech probability that counts as speech
    end_silence_s: float = 1.5      # this much without speech ends the question
    min_speech_s: float = 0.25      # less speech than this in total is not a question
    margin_s: float = 0.5           # kept before and after the speech; Whisper drops clipped onsets
    max_question_s: float = 60.0    # cut here even without a pause

    def __post_init__(self):
        if not 0 < self.threshold < 1:
            raise ValueError("the speech threshold must be between 0 and 1")
        if min(self.end_silence_s, self.min_speech_s, self.margin_s) < 0 or self.max_question_s <= 0:
            raise ValueError("listening times cannot be negative")
        if self.end_silence_s < self.margin_s:
            raise ValueError("the end pause cannot be shorter than the margin")


@dataclass(frozen=True)
class Question:
    start: int                      # first sample, counted from the start of listening
    audio: np.ndarray
    speech_s: float                 # how much of it the detector took for speech
    ended_by: str                   # "pause", "max_length", "stopped" or "link_lost"


class Endpointer:
    """feed() audio in any chunk size; returns the questions that ended in it."""

    def __init__(self, vad, settings: EndpointSettings = EndpointSettings()):
        self.vad, self.s = vad, settings
        self.position = 0                     # samples taken in so far
        self._rest = np.zeros(0, np.int16)    # less than one frame, waiting for more
        self._before: deque = deque(maxlen=max(1, int(np.ceil(settings.margin_s / FRAME_S))))
        self._frames: list[np.ndarray] = []   # the current question, or empty
        self._start = 0
        self._speech = 0                      # frames with speech in the current question
        self._quiet = 0                       # frames since the last speech
        self.ignored = 0                      # starts thrown away for too little speech

    @property
    def active(self) -> bool:
        return bool(self._frames)

    def feed(self, pcm: np.ndarray) -> list[Question]:
        x = np.concatenate([self._rest, np.asarray(pcm, np.int16)])
        self.position += len(pcm)
        done = []
        first = self.position - len(x)
        n = len(x) // FRAME
        for i in range(n):
            q = self._frame(x[i * FRAME:(i + 1) * FRAME].copy(), first + i * FRAME)
            if q is not None:
                done.append(q)
        self._rest = x[n * FRAME:].copy()
        return done

    def finish(self, why: str = "stopped") -> list[Question]:
        """Listening stops, or the link is gone: end the current question now."""
        q = self._end(why) if self._frames else None
        return [q] if q else []

    def _frame(self, frame: np.ndarray, at: int) -> Question | None:
        speech = self.vad(frame) >= self.s.threshold
        if not self._frames:
            if speech:
                self._frames = [*self._before, frame]
                self._start = at - FRAME * len(self._before)
                self._speech, self._quiet = 1, 0
            self._before.append(frame)
            return None
        self._frames.append(frame)
        self._before.append(frame)
        self._speech += speech
        self._quiet = 0 if speech else self._quiet + 1
        if self._quiet * FRAME_S >= self.s.end_silence_s:
            return self._end("pause")
        if len(self._frames) * FRAME_S >= self.s.max_question_s:
            return self._end("max_length")
        return None

    def _end(self, why: str) -> Question | None:
        extra = max(0, self._quiet - int(np.ceil(self.s.margin_s / FRAME_S)))
        frames = self._frames[:len(self._frames) - extra]
        start, speech_s = self._start, self._speech * FRAME_S
        self._frames = []
        self.vad.reset()
        if speech_s < self.s.min_speech_s:
            self.ignored += 1
            return None
        if why == "max_length":
            self._before.clear()        # the next question goes on where this one was cut
        return Question(start, np.concatenate(frames), speech_s, why)
