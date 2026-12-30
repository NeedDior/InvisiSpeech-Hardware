"""Host-side preprocessing: decoded 8 kHz int16 -> 16 kHz float32 for Whisper."""

from __future__ import annotations

import numpy as np
from scipy import signal


def to_whisper_input(pcm8k: np.ndarray, mode: str = "full") -> np.ndarray:
    """mode:
      "minimal": int16 -> float, polyphase resample 8k -> 16k.
      "full":    also DC block, 60-3800 Hz band-pass, high-frequency tilt boost
                 (+6 dB/oct above 1 kHz, capped at +12 dB; GUESS at undoing part of
                 the bone-conduction low-pass), peak normalisation to -3 dBFS.
    """
    x = pcm8k.astype(np.float32) / 32768.0
    if mode == "full":
        x = signal.sosfiltfilt(signal.butter(4, [60, 3800], "bandpass", fs=8000, output="sos"), x)
        x = _tilt_boost(x, 8000)
    y = signal.resample_poly(x, 2, 1).astype(np.float32)
    if mode == "full":
        peak = float(np.max(np.abs(y))) + 1e-9
        y = y / peak * 10 ** (-3 / 20)
    return y.astype(np.float32)


def _tilt_boost(x: np.ndarray, fs: int, corner: float = 1000.0, max_db: float = 12.0) -> np.ndarray:
    # first-order shelf: H(s) = (1 + s/wc) / (1 + s/(wc*g)), g = max gain
    g = 10 ** (max_db / 20)
    wc = 2 * np.pi * corner
    b, a = signal.bilinear([1 / wc, 1], [1 / (wc * g), 1], fs)
    return signal.lfilter(b, a, x)
