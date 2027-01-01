"""Things a sensor on the jaw would pick up that are not speech. All of these are guesses.

Nobody has recorded them with this sensor. The shapes come from what the movements are (short soft
clicks, bursts at chewing speed, thumps at walking speed), with random timing and tone, so they are a
stress test for the listening code and not a prediction of how often it will be fooled.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

FS = 16000


def _band(rng, n, lo, hi):
    return signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=FS, output="sos"), rng.standard_normal(n + 800))[800:]


def _burst(rng, seconds, lo, hi, attack=0.01):
    """Noise that starts fast and dies away."""
    n = int(seconds * FS)
    t = np.arange(n) / FS
    return _band(rng, n, lo, hi) * np.minimum(1, t / attack) * np.exp(-4 * t / seconds)


def _ring(rng, freq, decay):
    t = np.arange(int(5 * decay * FS)) / FS
    return np.sin(2 * np.pi * freq * t) * np.exp(-t / decay)


def _place(n, items):
    y = np.zeros(n)
    for at, x in items:
        i = int(at * FS)
        x = x[:max(0, n - i)]
        y[i:i + len(x)] += x
    return y


def swallow(rng):
    """Two or three soft clicks with a short wet noise between them, under a second."""
    t, items = 0.0, []
    for _ in range(rng.integers(2, 4)):
        items.append((t, _ring(rng, rng.uniform(150, 600), rng.uniform(0.004, 0.012)) * 1.5))
        items.append((t, _burst(rng, rng.uniform(0.08, 0.25), 100, 1200)))
        t += rng.uniform(0.15, 0.35)
    return _place(int((t + 0.3) * FS), items)


def chew(rng):
    """Four seconds of crunches at 1 to 2 per second."""
    t, items, step = 0.0, [], rng.uniform(0.5, 0.95)
    while t < 3.7:
        items.append((t, _burst(rng, rng.uniform(0.1, 0.3), 100, rng.uniform(800, 3000)) * rng.uniform(0.6, 1.2)))
        t += step * rng.uniform(0.85, 1.15)
    return _place(4 * FS, items)


def teeth(rng):
    """One to four tooth clicks."""
    n = rng.integers(1, 5)
    return _place(int(1.6 * FS), [(0.35 * i + rng.uniform(0, 0.1), _ring(rng, rng.uniform(700, 2500),
                                                                       rng.uniform(0.003, 0.01))) for i in range(n)])


def rub(rng):
    """The sensor or its wire sliding on skin or cloth."""
    n = int(rng.uniform(0.6, 2.5) * FS)
    slow = np.abs(signal.sosfilt(signal.butter(2, 4, fs=FS, output="sos"), rng.standard_normal(n + FS)))[FS:]
    return _band(rng, n, 80, rng.uniform(400, 2500)) * slow / (slow.max() + 1e-9)


def steps(rng):
    """Four seconds of walking: low thumps about twice a second."""
    step = rng.uniform(0.45, 0.6)
    return _place(4 * FS, [(i * step, _ring(rng, rng.uniform(60, 140), rng.uniform(0.02, 0.05)))
                           for i in range(int(4 / step))])


def cough(rng):
    n = rng.integers(1, 4)
    return _place(int((0.45 * n + 0.2) * FS), [(0.45 * i, _burst(rng, rng.uniform(0.2, 0.4), 200, 2500))
                                               for i in range(n)])


def hum(rng):
    """Humming or a voiced "mm": the hardest one, since it is made with the voice."""
    n = int(rng.uniform(0.5, 2.0) * FS)
    f = rng.uniform(90, 220) * (1 + 0.03 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * np.arange(n) / FS))
    ph = 2 * np.pi * np.cumsum(f) / FS
    return sum(np.sin(k * ph) / k ** 1.5 for k in range(1, 8)) * np.hanning(n) ** 0.3


KINDS = {f.__name__: f for f in (swallow, chew, teeth, rub, steps, cough, hum)}


def make(kind: str, rng: np.random.Generator, loudest: float) -> np.ndarray:
    """One event whose loudest 20 ms has the RMS `loudest`, high-passed like the sensor model."""
    x = signal.sosfilt(signal.butter(2, 80, "highpass", fs=FS, output="sos"), KINDS[kind](rng))
    m = len(x) // 320
    return x * loudest / (np.sqrt((x[:m * 320].reshape(m, 320) ** 2).mean(1)).max() + 1e-12)
