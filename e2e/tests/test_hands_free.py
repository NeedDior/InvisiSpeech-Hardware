"""Hands-free, whole chain: one long stream with two questions, chewing and a knock, through both real commands."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chain  # noqa: E402
import disturb  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (chain.RX_MODELS / "sherpa-onnx-whisper-base.en").exists()
    or not (chain.RX_MODELS / "silero-vad").exists()
    or not (chain.TALK_MODELS / "vits-piper-en_US-libritts_r-medium").exists(),
    reason="models not downloaded (receiver/fetch_models.sh base.en vad, responder/fetch_models.sh)")


def test_two_questions_and_noises_give_two_answers(tmp_path):
    from invisirx.cli import main as receiver
    from invisirx.session import write_wav
    from invisitalk.cli import main as talk

    chain.build_harness()
    tts = chain.sim_models.make_tts(num_threads=2)
    rng = np.random.default_rng(0)
    gap = np.zeros(int(2.5 * chain.FS))
    # Questions Whisper base.en hears well in this voice: the test is about finding them.
    ask = [chain.channel.vibration_model(chain.synthesize(tts, t, 312), chain.CONDITIONS["clear"], rng)
           for t in ("how much is five times five times five", "How much is 17 times 23?")]
    loud = 519 * 2
    pdm = np.concatenate([gap, disturb.make("chew", rng, loud), gap, ask[0], gap, disturb.make("rub", rng, loud), gap,
                          ask[1], gap])
    pdm = pdm + rng.normal(0, 50, len(pdm))
    pk = [chain.pv.decode_packet(chain.pv.parse_packet(p)) for p in chain.firmware_packets(np.round(pdm).astype(np.int16))]
    write_wav(tmp_path / "day.wav", np.concatenate(pk))
    out = tmp_path / "rec"
    assert receiver(["listen", "--simulate", str(tmp_path / "day.wav"), "--speed", "20", "--out", str(out)]) == 0
    sides = sorted(out.glob("*.json"))
    assert len(sides) == 2
    assert talk(["follow", str(out), "--include-existing", "--exit-after", "2", "--backend", "echo", "--deterministic",
                 "--out-wav", str(tmp_path / "replies")]) == 0
    r = [json.loads(s.read_text())["response"] for s in sides]
    assert [x["outcome"] for x in r] == ["math_direct"] * 2
    assert "125" in r[0]["reply_spoken"] and "391" in r[1]["reply_spoken"]
    assert len(list((tmp_path / "replies").glob("*.wav"))) == 2


def test_start_phrase_keeps_the_question_and_forgets_the_talk(tmp_path, capsys):
    from invisirx.cli import main as receiver
    from invisirx.session import write_wav

    tts = chain.sim_models.make_tts(num_threads=2)
    gap = np.zeros(int(2.5 * chain.FS))
    lines = ("Hello Peter, see you at the library.", "Hello computer, how much is 17 times 23?")
    speech = np.concatenate([gap, *(x for t in lines for x in (chain.synthesize(tts, t, 312), gap))])
    write_wav(tmp_path / "day.wav", np.clip(speech[::2] * 20000, -32768, 32767).astype(np.int16))
    out = tmp_path / "rec"
    assert receiver(["listen", "--simulate", str(tmp_path / "day.wav"), "--speed", "20", "--out", str(out),
                     "--start-phrase"]) == 0
    texts = [json.loads(p.read_text())["transcript"]["text"] for p in out.glob("*.json")]
    assert len(texts) == 1 and "17 times 23" in texts[0] and "omputer" not in texts[0]
    printed = capsys.readouterr().out
    assert "Peter" not in printed and "Ignored something without the start phrase." in printed
