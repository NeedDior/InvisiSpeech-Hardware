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


def to_whisper_input(pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> np.ndarray:
    from scipy import signal

    x = np.asarray(pcm, dtype=np.float32) / 32768.0
    if rate != WHISPER_RATE:
        g = np.gcd(rate, WHISPER_RATE)
        x = signal.resample_poly(x, WHISPER_RATE // g, rate // g)
    # Whisper drops onsets when speech starts at sample 0; pad 0.3 s each side.
    pad = np.zeros(int(0.3 * WHISPER_RATE), dtype=np.float32)
    return np.concatenate([pad, x.astype(np.float32), pad])


def _sha256_files(paths) -> str:
    """One hash over the model files, recorded with every transcript."""
    import hashlib

    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


class WhisperTranscriber:
    def __init__(self, model: str = "base.en", models_dir: Path | None = None, int8: bool = True,
                 num_threads: int = 2):
        try:
            import sherpa_onnx
        except ImportError as e:
            raise RuntimeError("transcription needs sherpa-onnx: pip install sherpa-onnx==1.13.8") from e
        d = Path(models_dir or DEFAULT_MODELS) / f"sherpa-onnx-whisper-{model}"
        suf = ".int8.onnx" if int8 else ".onnx"
        enc, dec, tok = d / f"{model}-encoder{suf}", d / f"{model}-decoder{suf}", d / f"{model}-tokens.txt"
        for p in (enc, dec, tok):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing; run receiver/fetch_models.sh {model}")
        self.model = model
        self.model_sha256 = _sha256_files([enc, dec, tok])
        self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(enc), decoder=str(dec), tokens=str(tok), language="en", task="transcribe",
            num_threads=num_threads)

    def transcribe(self, pcm: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> str:
        s = self._rec.create_stream()
        s.accept_waveform(WHISPER_RATE, to_whisper_input(pcm, rate))
        self._rec.decode_stream(s)
        return s.result.text.strip()
