import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invisirx.simdevice import encode_stream  # noqa: E402


def speechlike(seconds: float = 2.0, fs: int = 8000, seed: int = 0) -> np.ndarray:
    """Harmonic source with a moving envelope plus noise, int16."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / fs
    x = sum((1.0 / k) * np.sin(k * ph) for k in range(1, 20))
    x = x * (0.5 + 0.5 * np.sin(2 * np.pi * 2.3 * t) ** 2) + 0.05 * rng.standard_normal(len(t))
    return np.round(x / np.max(np.abs(x)) * 8000).astype(np.int16)


@pytest.fixture
def audio():
    return speechlike()


@pytest.fixture
def packets(audio):
    return encode_stream(audio)
