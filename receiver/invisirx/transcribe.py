"""Offline Whisper transcription of received audio (sherpa-onnx, CPU).

Same engine, model files and pinned version as the simulation pipeline (sim/),
so bench results and simulated results are comparable. Nothing leaves the laptop.
Models: ./fetch_models.sh (Whisper tiny.en / base.en / small.en ONNX from the
sherpa-onnx GitHub releases, SHA-256 checked).

Input handling follows the simulation's finding that extra EQ did not help:
int16 at 8 kHz -> float -> polyphase resample to 16 kHz, nothing else. Lost
spans are already zeros in the reassembled audio.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .protocol import SAMPLE_RATE_HZ

DEFAULT_MODELS = Path(os.environ.get("INVISIRX_MODELS", Path(__file__).resolve().parents[1] / "models"))
WHISPER_RATE = 16000
# Whisper reads at most 30 s and sherpa-onnx drops the rest without an error, so longer
# recordings are cut into pieces at a quiet moment (0.6 s of padding is added to each piece).
MAX_PIECE_S = 28.0
MIN_PIECE_S = 14.0


def to_whisper_input(pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> np.ndarray:
    from scipy import signal

    x = np.asarray(pcm, dtype=np.float32) / 32768.0
    if rate != WHISPER_RATE:
        g = np.gcd(rate, WHISPER_RATE)
        x = signal.resample_poly(x, WHISPER_RATE // g, rate // g)
    # Whisper drops onsets when speech starts at sample 0; pad 0.3 s each side.
    pad = np.zeros(int(0.3 * WHISPER_RATE), dtype=np.float32)
    return np.concatenate([pad, x.astype(np.float32), pad])


def split_at_pauses(pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> list[np.ndarray]:
    """Pieces of at most MAX_PIECE_S that add up to the input, cut in the quietest 0.4 s available."""
    pcm = np.asarray(pcm)
    pieces, start, win = [], 0, int(0.4 * rate)
    while len(pcm) - start > MAX_PIECE_S * rate:
        lo, hi = start + int(MIN_PIECE_S * rate), start + int(MAX_PIECE_S * rate)
        power = np.concatenate([[0.0], np.cumsum(pcm[lo:hi].astype(np.float64) ** 2)])
        cut = lo + int(np.argmin(power[win:] - power[:-win])) + win // 2
        pieces.append(pcm[start:cut])
        start = cut
    return [*pieces, pcm[start:]]


def model_files(model: str, models_dir: Path, int8: bool = True) -> tuple[Path, Path, Path]:
    """(encoder, decoder, tokens) of a downloaded Whisper model."""
    d = models_dir / f"sherpa-onnx-whisper-{model}"
    suf = ".int8.onnx" if int8 else ".onnx"
    files = d / f"{model}-encoder{suf}", d / f"{model}-decoder{suf}", d / f"{model}-tokens.txt"
    for p in files:
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run receiver/fetch_models.sh {model}")
    return files


def sha256_files(paths) -> str:
    """One hash over the model files, recorded with every transcript."""
    import hashlib

    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


class WhisperTranscriber:
    engine = "sherpa-onnx whisper"

    def __init__(self, model: str = "base.en", models_dir: Path | None = None, int8: bool = True,
                 num_threads: int = 2):
        try:
            import sherpa_onnx
        except ImportError as e:
            raise RuntimeError("transcription needs sherpa-onnx: pip install sherpa-onnx==1.13.8") from e
        enc, dec, tok = model_files(model, Path(models_dir or DEFAULT_MODELS), int8)
        self.model = model
        self.model_sha256 = sha256_files([enc, dec, tok])
        self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(enc), decoder=str(dec), tokens=str(tok), language="en", task="transcribe",
            num_threads=num_threads)

    def transcribe(self, pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> str:
        texts = []
        for piece in split_at_pauses(pcm, rate):
            s = self._rec.create_stream()
            s.accept_waveform(WHISPER_RATE, to_whisper_input(piece, rate))
            self._rec.decode_stream(s)
            texts.append(s.result.text.strip())
        return " ".join(t for t in texts if t)
