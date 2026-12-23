"""Whole chain, real code at every step after the sensor model. Needs g++ and the downloaded models."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chain  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (chain.RX_MODELS / "sherpa-onnx-whisper-base.en").exists()
    or not (chain.TALK_MODELS / "vits-piper-en_US-libritts_r-medium").exists(),
    reason="models not downloaded (receiver/fetch_models.sh base.en, responder/fetch_models.sh)")


@pytest.fixture(scope="module")
def voice():
    chain.build_harness()
    tts = chain.sim_models.make_tts(num_threads=2)
    return lambda text: chain.sim_models.synthesize(tts, text, 312)


def ask(tmp_path, wavs) -> dict:
    """The two real commands: transcribe the recording, then answer it. Returns the response record."""
    from invisirx.cli import _transcribe_into
    from invisitalk.cli import main as talk

    _transcribe_into(wavs, "base.en", str(chain.RX_MODELS))
    sides = [w.with_suffix(".json") for w in wavs]
    assert talk(["respond", *map(str, sides), "--backend", "echo", "--deterministic",
                 "--out-wav", str(tmp_path / "replies")]) == 0
    assert (tmp_path / "replies" / f"{sides[0].stem}_reply.wav").exists()
    return json.loads(sides[0].read_text())["response"]


def test_math_question_to_spoken_answer(voice, tmp_path):
    pk = chain.firmware_packets(chain.sensor(voice("how much is five times five times five"), "clear"))
    res, _ = chain.receive(tmp_path, "q", packets=pk)
    r = ask(tmp_path, res.wavs)
    assert r["outcome"] == "math_direct" and r["reply_spoken"] == "5 times 5 times 5 is 125."


def test_question_after_30_seconds_is_not_lost(voice, tmp_path):
    q = [q for q in chain.load_questions(chain.ROOT / "e2e/questions/long_v1.jsonl") if q["id"] == "l09"][0]
    pause = np.zeros(int(1.5 * chain.FS), np.float32)
    speech = np.concatenate([x for c in q["chunks"] for x in (voice(c), pause)])
    res, _ = chain.receive(tmp_path, "q", packets=chain.firmware_packets(chain.sensor(speech, "clear")))
    assert json.loads(res.wavs[0].with_suffix(".json").read_text())["duration_s"] > 31
    heard = ask(tmp_path, res.wavs)["input_text"].lower()
    assert "farmer" in heard and "does he have to buy" in heard


def test_link_drop_in_the_middle_gives_one_answer(voice, tmp_path):
    speech = voice("Maria buys four notebooks that cost three dollars each. How much does she pay?")
    pcm = np.clip(np.round(speech[::2] * 20000), -32768, 32767).astype(np.int16)
    res, _ = chain.receive(tmp_path, "q", audio8k=pcm, faults=chain.Faults(disconnect_after_packets=45), speed=10)
    assert len(res.wavs) == 2 and res.reconnects == 1
    r = ask(tmp_path, res.wavs)
    assert "notebooks" in r["input_text"] and "how much" in r["input_text"].lower()
    assert r["clean"]["low_confidence"]
    assert json.loads(res.wavs[1].with_suffix(".json").read_text())["response"] == {"answered_in": "q_seg0.json"}
