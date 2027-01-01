import json

import pytest

from invisitalk.commands import CommandSet
from invisitalk.llm import Backend, LLMError, LLMReply
from invisitalk.pipeline import LLM_DOWN_REPLY, MISSED_REPLY, NO_COMMAND_REPLY, REPAIR_BELOW, Responder
from invisitalk.speech import WavPlayer


class Recorder(Backend):
    name, model = "fake", "fake-1"

    def __init__(self, reply="**Sure.** It is noon.", fail=False):
        self.calls, self.reply, self.fail = [], reply, fail

    def chat(self, system, messages):
        self.calls.append([dict(m) for m in messages])
        if self.fail:
            raise LLMError("down")
        return LLMReply(self.reply, self.model, self.name, "end_turn")


def test_clean_text_reaches_llm_and_reply_is_speech_ready():
    b = Recorder()
    t = Responder(b).handle("what time is it [BLANK_AUDIO]")
    assert b.calls[0][-1]["content"] == "what time is it"
    assert t.outcome == "answered" and t.reply_raw.startswith("**") and t.reply_spoken is None  # no TTS
    assert Responder(b).history == []


def test_low_confidence_is_marked_for_the_llm():
    b = Recorder()
    Responder(b).handle("how far is the", loss_ratio=0.12)
    msg = b.calls[0][-1]["content"]
    assert msg.startswith("[low-confidence transcript:") and "12% of the audio was lost" in msg
    assert msg.endswith("how far is the")


def test_history_is_kept_and_trimmed():
    b = Recorder(reply="Ok.")
    r = Responder(b, max_history_turns=2)
    for i in range(4):
        r.handle(f"request number {i} please")
    assert len(b.calls[-1]) == 5  # 2 earlier turns (4 messages) + the new one
    assert b.calls[-1][0]["content"] == "request number 1 please"
    r.reset()
    r.handle("fresh start now please")
    assert len(b.calls[-1]) == 1


def test_noise_is_not_sent_to_llm(tts, tmp_path):
    b = Recorder()
    r = Responder(b, tts, WavPlayer(tmp_path / "x.wav"), discreet=False)
    t = r.handle("Thank you.")
    assert b.calls == [] and t.outcome == "dropped" and t.reply_spoken == MISSED_REPLY
    t = r.handle("")
    assert t.outcome == "dropped" and t.reply_spoken is None  # nothing heard: stay silent
    t = Responder(b, tts, WavPlayer(tmp_path / "y.wav"), on_drop="silent").handle("Thank you.")
    assert t.reply_spoken is None
    t = Responder(b, tts, WavPlayer(tmp_path / "z.wav")).handle("Thank you.")  # discreet default
    assert t.reply_spoken == "(tone: missed)" and (tmp_path / "z.wav").stat().st_size < 20000


def test_command_mode():
    cs = CommandSet(["turn off the lights", "call my mother"])
    b = Recorder()
    t = Responder(b, commands=cs).handle("turn of the lights")
    assert b.calls[0][-1]["content"] == "turn off the lights" and t.clean["snapped_from"] == "turn of the lights"
    t = Responder(b, commands=cs, commands_only=True).handle("tell me a story about dragons")
    assert t.outcome == "no_command" and len(b.calls) == 1
    t = Responder(b, commands=cs).handle("tell me a story about dragons")
    assert t.outcome == "answered" and len(b.calls) == 2
    with pytest.raises(ValueError):
        Responder(b, commands_only=True)


def test_snapped_short_command_is_confident():
    cs = CommandSet(["yes", "no", "help"])
    b = Recorder()
    Responder(b, commands=cs).handle("yes")
    assert b.calls[0][-1]["content"] == "yes"


def test_llm_error_is_spoken_and_logged(tts, tmp_path):
    log = tmp_path / "turns.jsonl"
    r = Responder(Recorder(fail=True), tts, WavPlayer(tmp_path / "e.wav"), log_path=log, discreet=False)
    t = r.handle("what is the weather like today")
    assert t.outcome == "llm_error" and t.reply_spoken == LLM_DOWN_REPLY and t.error == "down"
    assert r.history == []
    row = json.loads(log.read_text().splitlines()[0])
    assert row["outcome"] == "llm_error" and row["responder_version"]


def test_full_turn_with_speech_and_timing(tts, tmp_path):
    p = WavPlayer(tmp_path / "t.wav")
    t = Responder(Recorder(), tts, p).handle("what time is it")
    assert t.reply_spoken == "Sure. It is noon."
    assert (tmp_path / "t.wav").exists()
    tm = t.timing_s
    assert tm["sentences"] == 2 and 0 < tm["to_first_audio"] <= tm["total"] and tm["audio"] > 1.0


def test_history_zero_keeps_no_context():
    from invisitalk.llm import EchoBackend
    r = Responder(EchoBackend(), max_history_turns=0)
    r.handle("what is the capital of France")
    r.handle("what is 2 plus 3")
    assert r.history == []


def test_unsure_question_is_asked_for_again_not_answered():
    b = Recorder()
    r = Responder(b)
    t = r.handle("what is the capital of trance", confidence=0.5)
    assert t.outcome == "unsure" and b.calls == [] and r.history == [] and t.confidence == 0.5
    # The repeat is clear: answered as a normal question, with no trace of the first try.
    t = r.handle("what is the capital of France", confidence=0.95)
    assert t.outcome == "answered" and b.calls[0] == [{"role": "user", "content": "what is the capital of France"}]
    # And the next unclear question is asked for again.
    assert r.handle("what is a cinnamon", confidence=0.5).outcome == "unsure"


def test_unclear_twice_goes_to_the_llm_with_both_versions():
    b = Recorder()
    r = Responder(b)
    r.handle("what is a cinnamon for big", confidence=0.5)
    t = r.handle("what is a synonym for pig", confidence=0.6)
    msg = b.calls[0][-1]["content"]
    assert t.outcome == "answered" and msg.startswith("[low-confidence transcript:")
    assert "what is a cinnamon for big" in msg and msg.endswith("\nwhat is a synonym for pig")
    assert r.handle("something else entirely now", confidence=0.5).outcome == "unsure"


def test_a_late_unclear_question_is_not_taken_for_a_repeat(monkeypatch):
    from invisitalk import pipeline
    now = [1000.0]
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])
    r = Responder(Recorder())
    r.handle("first unclear question here", confidence=0.5)
    now[0] += pipeline.REPEAT_WINDOW_S + 1
    assert r.handle("another unclear question here", confidence=0.5).outcome == "unsure"


def test_unsure_arithmetic_is_not_calculated():
    r = Responder(Recorder())
    assert r.handle("what is 15 times 80", confidence=0.4).outcome == "unsure"
    assert r.handle("what is 50 times 80", confidence=0.9).outcome == "math_direct"


def test_ask_again_can_be_turned_off_and_ignores_missing_confidence():
    b = Recorder()
    assert Responder(b, min_confidence=0).handle("how far is the moon", confidence=0.01).outcome == "answered"
    assert Responder(b).handle("how far is the moon").outcome == "answered"
    assert b.calls[0] == b.calls[1] == [{"role": "user", "content": "how far is the moon"}]


def test_clear_command_match_settles_an_unsure_transcript():
    r = Responder(Recorder(), commands=CommandSet(["turn on the lights"]))
    assert r.handle("turn on the light", confidence=0.4).outcome == "answered"



class Repairer(Recorder):
    def chat(self, system, messages):
        repair = "readings" in system and len(messages) == 1 and messages[0]["content"].startswith("1. ")
        self.calls.append([dict(m) for m in messages])
        return LLMReply(self.repair if repair else self.reply, self.model, self.name, "end_turn")


OTHERS = ["what is the past participle of those", "What is the past participle of go?"]


def test_an_unsure_question_is_repaired_from_the_other_readings_before_it_is_answered():
    b = Repairer(reply="Gone.")
    b.repair = "What is the past participle of go?"
    t = Responder(b, repair_below=REPAIR_BELOW).handle("What is the past participle of those?", confidence=0.9, others=OTHERS)
    assert b.calls[0][-1]["content"] == "1. What is the past participle of those?\n2. What is the past participle of go?"
    assert b.calls[1][-1]["content"] == t.sent_to_llm == "What is the past participle of go?"
    assert len(t.readings) == 2 and t.reply_raw == "Gone." and t.input_text.endswith("those?")


@pytest.mark.parametrize("bad", ["The past participle of go is gone, which is used with have or had.", "",
                                 "What is the past participle of 7?"])
def test_an_answer_or_invention_instead_of_a_repair_is_not_used(bad):
    b = Repairer()
    b.repair = bad
    t = Responder(b, repair_below=REPAIR_BELOW).handle("What is the past participle of those?", confidence=0.9, others=OTHERS)
    assert t.sent_to_llm == "What is the past participle of those?"


def test_no_repair_unless_asked_for():
    b = Repairer()
    Responder(b).handle("What is the past participle of those?", confidence=0.9, others=OTHERS)
    assert [c[-1]["content"][:4] for c in b.calls] == ["What"]


def test_no_repair_when_sure_when_readings_agree_or_for_plain_arithmetic():
    b = Repairer()
    r = Responder(b, repair_below=REPAIR_BELOW)
    r.handle("What is the past participle of those?", confidence=0.99, others=OTHERS)
    r.handle("How long is 1,000 meters?", confidence=0.9, others=["How long is 1000 meters"])
    assert [c[-1]["content"][0] for c in b.calls] == ["W", "H"]
    assert r.handle("What is 7 times 8?", confidence=0.9, others=["What is 7 times 9?"]).outcome == "math_direct"
    assert len(b.calls) == 2


def test_a_repair_can_make_arithmetic_solvable():
    b = Repairer()
    b.repair = "What is 7 cubed?"
    t = Responder(b, repair_below=REPAIR_BELOW).handle("What is 17?", confidence=0.9, others=["What is 7 cubed?"])
    assert t.outcome == "math_direct" and "343" in t.reply_raw
