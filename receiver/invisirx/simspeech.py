"""Speech for the simulated device during `collect --simulate`, so the whole tool can be tried with no hardware.

* `wav_source(path)`: one WAV, looped (tests the plumbing only; labels will not match).
* `tts_source(models_dir)`: each prompt is spoken by the offline piper/VITS voice used in sim/
  (sherpa-onnx, fetched with `./fetch_models.sh tts`). The audio matches the label, so
  `dataset eval` on a simulated dataset gives a meaningful WER for the plumbing. It is
  clean air speech, not sensor vibration, so the number says nothing about silent speech.

Takes made this way are marked "simulated" and left out of exports and evaluations
unless --include-simulated is given.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .protocol import SAMPLE_RATE_HZ

TTS_DIR = "vits-piper-en_US-libritts_r-medium"


def _to8k(x: np.ndarray, rate: int) -> np.ndarray:
    from scipy import signal

    x = np.asarray(x, dtype=np.float64)
    if rate != SAMPLE_RATE_HZ:
        g = np.gcd(int(rate), SAMPLE_RATE_HZ)
        x = signal.resample_poly(x, SAMPLE_RATE_HZ // g, int(rate) // g)
    return x


def tts_source(models_dir: Path, speaker: int = 0, level: float = 0.3, noise_dbfs: float = -60.0, seed: int = 0):
    """Return prompt -> int16 8 kHz audio: 0.3 s quiet, the spoken prompt, 0.6 s quiet, low noise throughout."""
    import sherpa_onnx

    d = Path(models_dir) / TTS_DIR
    if not (d / "en_US-libritts_r-medium.onnx").exists():
        raise FileNotFoundError(f"{d} missing; run receiver/fetch_models.sh tts")
    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(d / "en_US-libritts_r-medium.onnx"),
                                                   tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"),
                                                   noise_scale=0.0, noise_scale_w=0.0), num_threads=2))
    tts = sherpa_onnx.OfflineTts(cfg)
    rng = np.random.default_rng(seed)

    def audio_for(text: str) -> np.ndarray:
        if text:
            a = tts.generate(text, sid=speaker, speed=1.0)
            x = _to8k(a.samples, a.sample_rate)
            x = x / (np.max(np.abs(x)) + 1e-9) * level
        else:
            x = np.zeros(int(3 * SAMPLE_RATE_HZ))
        pad = lambda s: np.zeros(int(s * SAMPLE_RATE_HZ))  # noqa: E731
        y = np.concatenate([pad(0.3), x, pad(0.6)])
        y = y + rng.standard_normal(len(y)) * 10 ** (noise_dbfs / 20)
        return np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)

    return audio_for
