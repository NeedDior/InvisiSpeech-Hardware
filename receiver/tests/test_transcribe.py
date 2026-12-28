"""Whisper on received audio. Needs sherpa-onnx and a downloaded model; skipped otherwise.

Optional speech check: set INVISIRX_TEST_SPEECH=/path/to.wav and INVISIRX_TEST_TEXT="what it says".
"""

import os
from pathlib import Path

import numpy as np
import pytest

from invisirx.session import read_wav
from invisirx.transcribe import DEFAULT_MODELS, MAX_PIECE_S, split_at_pauses, to_whisper_input

MODEL = os.environ.get("INVISIRX_TEST_MODEL", "tiny.en")


def test_resample_to_16k():
    y = to_whisper_input(np.zeros(8000, np.int16), 8000)
    assert y.dtype == np.float32 and len(y) == 16000 + 2 * 4800


def test_long_recordings_are_cut_at_pauses_without_losing_audio():
    x = np.random.default_rng(0).integers(-5000, 5000, 70 * 8000).astype(np.int16)
    x[20 * 8000:21 * 8000] = 0
    x[45 * 8000:46 * 8000] = 0
    pieces = split_at_pauses(x, 8000)
    assert np.array_equal(np.concatenate(pieces), x)
    assert max(len(p) for p in pieces) <= MAX_PIECE_S * 8000
    cuts = np.cumsum([len(p) for p in pieces])[:-1] / 8000
    assert len(cuts) == 2 and 20 < cuts[0] < 21 and 45 < cuts[1] < 46
    assert len(split_at_pauses(x[:20 * 8000], 8000)) == 1


@pytest.mark.skipif(not (DEFAULT_MODELS / f"sherpa-onnx-whisper-{MODEL}").exists(), reason="model not downloaded")
@pytest.mark.skipif(not os.environ.get("INVISIRX_TEST_SPEECH"), reason="INVISIRX_TEST_SPEECH not set")
def test_speech_through_simulated_link_is_transcribed():
    import asyncio

    from scipy import signal

    from invisirx.record import RecordOptions, record
    from invisirx.simdevice import SimLink, SimulatedDevice
    from invisirx.transcribe import WhisperTranscriber

    pcm, rate = read_wav(Path(os.environ["INVISIRX_TEST_SPEECH"]))
    if rate != 8000:
        pcm = np.round(signal.resample_poly(pcm.astype(float), 8000, rate)).astype(np.int16)
    link = SimLink(SimulatedDevice(audio8k=pcm, speed=50))

    async def until():
        while not (link._task is not None and link._task.done()):
            await asyncio.sleep(0.02)
    res = asyncio.run(record(link, RecordOptions(keep_raw=False, out_dir=Path(os.environ.get("TMPDIR", "/tmp"))
                                                 / "invisirx_test", stem="speech", status_interval_s=999),
                             until=until(), say=lambda m: None))
    text = WhisperTranscriber(MODEL).transcribe(res.recorder.segments()[0].audio)
    want = os.environ.get("INVISIRX_TEST_TEXT", "").lower().split()
    got = "".join(c for c in text.lower() if c.isalnum() or c == " ").split()
    assert len(set(want) & set(got)) >= 0.7 * len(set(want)), text


def test_mel_filters_match_whispers():
    from invisirx.whisper_scored import mel_filters

    f = mel_filters()
    assert f.shape == (80, 201) and (f >= 0).all() and (f.max(axis=1) > 0).all()
    # First filter of the mel_80 table shipped with Whisper (bin 0 is zero, bin 1 is its peak).
    assert f[0, 0] == 0 and abs(f[0, 1] - 0.02486259) < 1e-6
    assert (np.diff(f.argmax(axis=1)) >= 0).all()


@pytest.mark.skipif(not (DEFAULT_MODELS / f"sherpa-onnx-whisper-{MODEL}").exists(), reason="model not downloaded")
def test_confidence_is_reported_and_written_to_the_sidecar(tmp_path):
    import json

    from conftest import speechlike
    from invisirx import cli
    from invisirx.session import write_wav
    from invisirx.whisper_scored import ScoredWhisper

    tr = ScoredWhisper(MODEL)
    assert tr.transcribe_scored(np.zeros(0, np.int16)).confidence is None
    s = tr.transcribe_scored(speechlike())
    assert 0 < s.confidence <= 1 and s.tokens >= 1

    wav = tmp_path / "a.wav"
    write_wav(wav, speechlike(), 8000)
    assert cli.main(["transcribe", str(wav), "--model", MODEL]) == 0
    t = json.loads(wav.with_suffix(".json").read_text())["transcript"]
    assert t["engine"] == "onnxruntime whisper" and abs(t["confidence"] - s.confidence) < 1e-3
    assert cli.main(["transcribe", str(wav), "--model", MODEL, "--no-confidence"]) == 0
    t = json.loads(wav.with_suffix(".json").read_text())["transcript"]
    assert t["engine"] == "sherpa-onnx whisper" and "confidence" not in t
