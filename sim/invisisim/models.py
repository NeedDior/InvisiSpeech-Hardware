"""Thin wrappers around sherpa-onnx (offline, CPU) for TTS and Whisper.

Models are fetched by fetch_models.sh from the sherpa-onnx GitHub releases and
checked against SHA-256 hashes. Nothing is sent over the network at run time.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy import signal

MODEL_DIR = Path(os.environ.get("INVISISIM_MODELS", Path(__file__).resolve().parents[1] / "models"))


# VITS samples random noise in its flow (noise_scale) and duration predictor
# (noise_scale_w), and sherpa-onnx exposes no seed. With both at 0 the same text
# and voice always give the same waveform, so every run synthesises the same
# corpus (checked by the SHA-256 manifest that run_experiment.py writes). The
# cost: less prosody variation than the model's default (0.667 / 0.8).
TTS_NOISE_SCALE = 0.0
TTS_NOISE_SCALE_W = 0.0


def make_tts(num_threads: int = 2, noise_scale: float = TTS_NOISE_SCALE, noise_scale_w: float = TTS_NOISE_SCALE_W):
    import sherpa_onnx
    d = MODEL_DIR / "vits-piper-en_US-libritts_r-medium"
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(d / "en_US-libritts_r-medium.onnx"),
                tokens=str(d / "tokens.txt"),
                data_dir=str(d / "espeak-ng-data"),
                noise_scale=noise_scale,
                noise_scale_w=noise_scale_w,
            ),
            num_threads=num_threads,
        ),
    )
    return sherpa_onnx.OfflineTts(cfg)


def synthesize(tts, text: str, speaker: int, fs_out: int = 16000, pad_s: float = 0.3) -> np.ndarray:
    """TTS at 16 kHz with pad_s of silence on each side (Whisper drops word onsets
    when speech starts at sample 0)."""
    audio = tts.generate(text, sid=speaker, speed=1.0)
    x = np.asarray(audio.samples, dtype=np.float64)
    g = np.gcd(int(audio.sample_rate), fs_out)
    y = signal.resample_poly(x, fs_out // g, int(audio.sample_rate) // g)
    pad = np.zeros(int(pad_s * fs_out))
    return np.concatenate([pad, y, pad]).astype(np.float32)


def make_whisper(size: str = "tiny.en", int8: bool = True, num_threads: int = 1):
    import sherpa_onnx
    d = MODEL_DIR / f"sherpa-onnx-whisper-{size}"
    suf = ".int8.onnx" if int8 else ".onnx"
    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(d / f"{size}-encoder{suf}"),
        decoder=str(d / f"{size}-decoder{suf}"),
        tokens=str(d / f"{size}-tokens.txt"),
        language="en",
        task="transcribe",
        num_threads=num_threads,
    )


def transcribe(rec, audio16k: np.ndarray) -> str:
    s = rec.create_stream()
    s.accept_waveform(16000, audio16k.astype(np.float32))
    rec.decode_stream(s)
    return s.result.text.strip()
