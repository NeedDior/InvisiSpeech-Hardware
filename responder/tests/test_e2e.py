"""Whole software chain without hardware.

    spoken question (TTS, another speaker) -> 8 kHz -> simulated device and BLE link, with loss
    -> receiver reassembly -> Whisper -> JSON sidecar -> responder -> spoken reply -> Whisper again

Needs the voice (./fetch_models.sh) and a Whisper model for the receiver
(receiver/fetch_models.sh base.en, or $INVISIRX_MODELS). Skipped otherwise.
"""

import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from invisitalk.metrics import wer as _wer
from invisitalk.cli import main as talk_main
from invisitalk.speech import write_wav

RECEIVER = Path(__file__).resolve().parents[2] / "receiver"
sys.path.insert(0, str(RECEIVER))
WHISPER_DIR = Path(os.environ.get("INVISIRX_MODELS", RECEIVER / "models"))
HAVE_WHISPER = (WHISPER_DIR / "sherpa-onnx-whisper-base.en" / "base.en-tokens.txt").exists()
needs_whisper = pytest.mark.skipif(not HAVE_WHISPER, reason="Whisper base.en not downloaded")


def _to_16k(x: np.ndarray, fs: int) -> np.ndarray:
    """Float or int16 audio -> int16 at 16 kHz (the replies go to headphones, not over BLE)."""
    x = np.asarray(x, dtype=float)
    if np.max(np.abs(x)) <= 1.0:
        x = x * 32767
    g = np.gcd(fs, 16000)
    return np.round(signal.resample_poly(x, 16000 // g, fs // g)).astype(np.int16)


def _read_16k(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
        return _to_16k(x, w.getframerate())


@needs_whisper
def test_tts_reply_is_intelligible_to_whisper(tts):
    from invisitalk.speech import Tts
    from invisirx.transcribe import WhisperTranscriber

    wt = WhisperTranscriber("base.en", WHISPER_DIR)
    voice = Tts()  # default (natural) noise scales: the voice the user hears
    sents = ["Tomorrow will be sunny with a high of twenty degrees.", "Sorry, I didn't catch that.",
             "Okay, I set a timer for ten minutes.", "Did you mean the weather for tomorrow?"]
    errs = [_wer(s, wt.transcribe(_to_16k(voice.synth(s), voice.sample_rate), 16000)) for s in sents]
    assert np.mean(errs) <= 0.1, errs


@needs_whisper
def test_question_through_simulated_link_to_spoken_reply(tts, tmp_path):
    from invisirx.cli import main as rx_main
    from invisirx.transcribe import WhisperTranscriber
    from invisitalk.speech import Tts

    asker = Tts(speaker=20, deterministic=True)  # a different voice from the reply voice
    q = "what is the weather like tomorrow"
    pad = np.zeros(int(0.3 * asker.sample_rate), np.float32)
    write_wav(tmp_path / "question.wav", np.concatenate([pad, asker.synth(q), pad]), asker.sample_rate)

    rec = tmp_path / "rec"
    rc = rx_main(["simulate", str(tmp_path / "question.wav"), "--speed", "50", "--device-loss", "0.02",
                  "--seed", "3", "--transcribe", "--model", "base.en", "--models", str(WHISPER_DIR),
                  "--out", str(rec), "--name", "q1"])
    assert rc == 0
    side = rec / "q1.json"
    heard = json.loads(side.read_text())["transcript"]["text"]
    assert _wer(q, heard) <= 0.34, heard

    out = tmp_path / "replies"
    assert talk_main(["respond", str(side), "--backend", "echo", "--deterministic", "--out-wav", str(out)]) == 0
    resp = json.loads(side.read_text())["response"]
    assert resp["outcome"] == "answered" and resp["reply_spoken"].startswith("You said:")
    wav = out / "q1_reply.wav"
    back = WhisperTranscriber("base.en", WHISPER_DIR).transcribe(_read_16k(wav), 16000)
    assert _wer(resp["reply_spoken"], back) <= 0.25, back


@needs_whisper
def test_spelled_words_are_intelligible(tts):
    """Letters read one at a time stay intelligible: under 10% letter errors through Whisper.

    Letter names are easy to confuse by ear (B/P, F/Y), so this is scored per letter.
    Deterministic voice, so the result does not change between runs.
    """
    from invisirx.transcribe import WhisperTranscriber
    from invisitalk.metrics import word_edit_distance
    from invisitalk.qa_eval import spelled_letters
    from invisitalk.speech import text_for_speech

    wt = WhisperTranscriber("base.en", WHISPER_DIR)
    err = tot = 0
    for word in ["necessary", "accommodate", "rhythm", "separate"]:
        said = text_for_speech(f"It's spelled {'-'.join(word.upper())}.")
        heard = wt.transcribe(_to_16k(tts.synth(said), tts.sample_rate), 16000)
        got = max(spelled_letters(heard), key=len, default="")
        err += word_edit_distance(list(word), list(got))
        tot += len(word)
    assert err / tot < 0.10, err / tot
