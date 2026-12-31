"""Offline text-to-speech (sherpa-onnx, CPU) and audio output.

The engine is sherpa-onnx 1.13.8 with a Piper VITS voice, the same engine and
version as sim/ and receiver/. Nothing is sent over the network at run time.
Voices come from ./fetch_models.sh (sherpa-onnx GitHub releases, SHA-256 checked).

Playback goes to the system's default output device unless one is named, so it
reaches Bluetooth headphones when they are the active output. Replies are split
into sentences: the first sentence plays while the rest is still being synthesized,
which shortens the wait before the user hears anything.
"""

from __future__ import annotations

import os
import queue
import re
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .numwords import spell_out_numbers

DEFAULT_MODELS = Path(os.environ.get("INVISITALK_MODELS", Path(__file__).resolve().parents[1] / "models"))
DEFAULT_VOICE = "vits-piper-en_US-libritts_r-medium"
DEFAULT_SPEAKER = 0
# Many Bluetooth headphones mute the start of a stream while the link wakes up.
WAKE_SILENCE_S = 0.25

_MD_RE = [
    (re.compile(r"```.*?```", re.S), " "),
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),
    (re.compile(r"https?://\S+"), " a link "),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M), ""),
    (re.compile(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1"), r"\2"),
]
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]+")
# A new sentence starts with a word (capital + lower case) or a digit, so spelled
# letters ("N. E. C.") stay in one piece.
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"']?(?:[A-Z][a-z']|[0-9]))")
# Letters spelled out with hyphens or commas: "N-E-C-E-S-S-A-R-Y" or "N, E, C".
_SPELLED_RE = re.compile(r"(?<![A-Za-z])[A-Za-z](?:(?:-|, ?|\. ?| )[A-Za-z](?![A-Za-z])){2,}")


def _spell_slowly(m: re.Match) -> str:
    # One letter per short "sentence": the voice reads hyphenated letters too fast to follow
    # (Whisper recovered 5 of 9 letters), and with full stops it reads all of them clearly.
    letters = re.findall(r"[A-Za-z]", m.group())
    return ". ".join(c.upper() for c in letters) + "."


def text_for_speech(text: str, max_chars: int = 300) -> str:
    """Strip markdown, URLs and emoji, join lines, and cut overly long replies at a sentence."""
    t = text or ""
    for rx, rep in _MD_RE:
        t = rx.sub(rep, t)
    t = _EMOJI_RE.sub(" ", t)
    t = _SPELLED_RE.sub(_spell_slowly, t)
    t = re.sub(r"(?<=[a-z]) (?=(?:[A-Z]\. ){2,})", ": ", t)  # pause before the first letter
    t = re.sub(r"\.\.+", ".", t)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    t = " ".join(ln if ln[-1] in ".!?,;:" else ln + "." for ln in lines) if len(lines) > 1 else " ".join(lines)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        t = cut[:end + 1] if end > 0 else cut.rsplit(" ", 1)[0] + "."
    return spell_out_numbers(t)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


@dataclass
class VoiceInfo:
    name: str
    speaker: int
    sample_rate: int
    num_speakers: int
    deterministic: bool


class Tts:
    """Piper VITS voice through sherpa-onnx.

    ``deterministic=True`` sets the VITS noise scales to 0: the same text always gives
    the same samples (the simulation relied on this), at the cost of a flatter voice.
    """

    def __init__(self, voice: str = DEFAULT_VOICE, models_dir: Path | None = None,
                 speaker: int = DEFAULT_SPEAKER, speed: float = 1.0, deterministic: bool = False,
                 num_threads: int = 2):
        try:
            import sherpa_onnx
        except ImportError as e:
            raise RuntimeError("TTS needs sherpa-onnx: pip install sherpa-onnx==1.13.8") from e
        d = Path(voice) if Path(voice).is_dir() else Path(models_dir or DEFAULT_MODELS) / voice
        onnx = sorted(p for p in d.glob("*.onnx")) if d.is_dir() else []
        if not onnx:
            raise FileNotFoundError(f"no voice in {d}; run responder/fetch_models.sh")
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(onnx[0]), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"))
        if deterministic:
            vits.noise_scale = 0.0
            vits.noise_scale_w = 0.0
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=num_threads))
        self._tts = sherpa_onnx.OfflineTts(cfg)
        if not 0 <= speaker < self._tts.num_speakers:
            raise ValueError(f"speaker {speaker} out of range 0..{self._tts.num_speakers - 1}")
        self.speaker, self.speed = speaker, speed
        self.info = VoiceInfo(d.name, speaker, int(self._tts.sample_rate), int(self._tts.num_speakers),
                              deterministic)

    @property
    def sample_rate(self) -> int:
        return self.info.sample_rate

    def synth(self, text: str) -> np.ndarray:
        """float32 mono at self.sample_rate."""
        a = self._tts.generate(text, sid=self.speaker, speed=self.speed)
        return np.asarray(a.samples, dtype=np.float32)


# --------------------------------------------------------------------------- players

class PlaybackError(RuntimeError):
    """The reply was made but could not be played (headphones gone, or only a loudspeaker left)."""


class Player:
    """Plays float32 chunks in order. ``play`` queues; ``wait`` blocks until done."""

    def start(self, sample_rate: int) -> None: ...
    def play(self, chunk: np.ndarray) -> None: ...
    def wait(self) -> None: ...
    def close(self) -> None: ...


class NullPlayer(Player):
    pass


class WavPlayer(Player):
    """Writes everything played in one reply to a WAV file (16-bit PCM)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._chunks: list[np.ndarray] = []
        self.sample_rate = 0

    def start(self, sample_rate):
        self._chunks, self.sample_rate = [], sample_rate

    def play(self, chunk):
        self._chunks.append(np.asarray(chunk, dtype=np.float32))

    def wait(self):
        x = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        write_wav(self.path, x, self.sample_rate)


class SoundDevicePlayer(Player):
    """Real-time output through PortAudio (python-sounddevice).

    ``device`` is an index or part of a device name; None uses the system default,
    which is the Bluetooth headphones when they are the selected output.

    The output is looked up again for every reply, because the system switches to the
    laptop's speakers when headphones disconnect. With ``allow_speakers=False`` such a
    reply is refused. Failures are raised by ``wait`` as PlaybackError.
    """

    def __init__(self, device: int | str | None = None, wake_silence_s: float = WAKE_SILENCE_S,
                 allow_speakers: bool = True):
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise RuntimeError("audio playback needs python-sounddevice and PortAudio "
                               "(pip install sounddevice; on Linux also apt install libportaudio2)") from e
        self._sd = sd
        self.device = device
        self.wake_silence_s = wake_silence_s
        self.allow_speakers = allow_speakers
        self._error: Exception | None = None
        self._q: queue.Queue = queue.Queue()
        self._t: threading.Thread | None = None
        self.first_audio_at: float | None = None

    def start(self, sample_rate):
        self.sample_rate = sample_rate
        self.first_audio_at = None
        self._error = None
        self._q = queue.Queue()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        if self.wake_silence_s > 0:
            self._q.put(np.zeros(int(self.wake_silence_s * sample_rate), np.float32))

    def _check_output(self) -> None:
        self._sd._terminate()   # PortAudio lists devices once, at start-up; list them again
        self._sd._initialize()
        if self.allow_speakers:
            return
        name = output_device_name(self.device)
        if looks_like_loudspeaker(name):
            raise PlaybackError(f"the output is now {name!r}, which looks like a loudspeaker")

    def _run(self):
        try:
            self._check_output()
            self._stream()
        except Exception as e:  # noqa: BLE001 - PortAudio, unknown device, loudspeaker
            self._error = e

    def _stream(self):
        with self._sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                   device=self.device) as s:
            while True:
                c = self._q.get()
                if c is None:
                    break
                if self.first_audio_at is None and np.any(c):
                    self.first_audio_at = time.perf_counter()
                s.write(np.ascontiguousarray(c, dtype=np.float32).reshape(-1, 1))

    def play(self, chunk):
        self._q.put(chunk)

    def wait(self):
        if self._t is not None:
            self._q.put(None)
            self._t.join()
            self._t = None
        if self._error is not None:
            e, self._error = self._error, None
            raise e if isinstance(e, PlaybackError) else PlaybackError(f"{type(e).__name__}: {e}") from e


def list_output_devices() -> list[tuple[int, str, bool]]:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        raise RuntimeError("listing devices needs python-sounddevice and PortAudio") from e
    default_out = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    return [(i, d["name"], i == default_out) for i, d in enumerate(sd.query_devices())
            if d["max_output_channels"] > 0]


def write_wav(path: Path, x: np.ndarray, rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(np.asarray(x, dtype=np.float64) * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def tone(kind: str, sample_rate: int, level: float = 0.15) -> np.ndarray:
    """Short, soft cues used instead of words in discreet mode.

    missed: one low 0.12 s tone ("didn't catch that"); error: two falling tones.
    """
    def beep(f, d):
        t = np.arange(int(d * sample_rate)) / sample_rate
        env = np.sin(np.pi * t / d) ** 2          # no clicks
        return (level * env * np.sin(2 * np.pi * f * t)).astype(np.float32)
    gap = np.zeros(int(0.06 * sample_rate), np.float32)
    if kind == "missed":
        return beep(440, 0.12)
    if kind == "error":
        return np.concatenate([beep(523, 0.1), gap, beep(392, 0.14)])
    raise ValueError(kind)


_HEADPHONE_WORDS = ("headphone", "headset", "airpods", "buds", "earphone", "earbud", "hands-free",
                    "handsfree", "a2dp", "bluetooth", "bose", "sony wh", "sony wf", "jabra", "beats")
_SPEAKER_WORDS = ("speaker", "built-in output", "built-in audio", "internal", "hdmi", "displayport",
                  "monitor", "tv")


def looks_like_loudspeaker(name: str) -> bool:
    """Heuristic on the device name: True for laptop speakers, HDMI, TVs; False for headphones.

    Used to refuse playing replies out loud in discreet mode. Names vary by OS and
    vendor, so unknown names count as not loudspeakers.
    """
    n = (name or "").lower()
    if any(w in n for w in _HEADPHONE_WORDS):
        return False
    return any(w in n for w in _SPEAKER_WORDS)


def output_device_name(device=None) -> str:
    import sounddevice as sd
    info = sd.query_devices(device, "output")
    return info["name"]


@dataclass
class SpeakTiming:
    first_chunk_ready_s: float   # synthesis of the first sentence done (playback can start)
    synth_total_s: float
    audio_s: float               # length of the speech
    sentences: int


def play_tone(kind: str, player: Player, sample_rate: int = 22050, volume: float = 1.0) -> None:
    player.start(sample_rate)
    player.play(tone(kind, sample_rate) * volume)
    player.wait()


def speak(tts: Tts, text: str, player: Player, volume: float = 1.0) -> SpeakTiming:
    """Synthesize sentence by sentence, handing each to the player as soon as it is ready.

    volume scales the samples (0..1). Discreet use wants it low: the system volume still
    applies on top, and in-ear headphones leak less at lower levels.
    """
    t0 = time.perf_counter()
    sents = split_sentences(text) or ([text] if text.strip() else [])
    player.start(tts.sample_rate)
    first = None
    n = 0
    for s in sents:
        x = tts.synth(s) * volume
        if first is None:
            first = time.perf_counter() - t0
        n += len(x)
        player.play(x)
        gap = np.zeros(int(0.12 * tts.sample_rate), np.float32)
        player.play(gap)
        n += len(gap)
    synth_total = time.perf_counter() - t0
    player.wait()
    return SpeakTiming(first or 0.0, synth_total, n / tts.sample_rate, len(sents))
