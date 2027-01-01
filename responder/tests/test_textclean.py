from invisitalk.commands import CommandSet
from invisitalk.textclean import clean_asr_text, collapse_repeats


def test_tags_removed():
    r = clean_asr_text("[BLANK_AUDIO] what time is it (music) ♪")
    assert r.text == "what time is it" and r.action == "respond" and "removed_tags" in r.flags
    assert not r.low_confidence


def test_hallucinations_and_empty_dropped():
    for s in ["Thank you.", " thanks for watching! ", "you", "[BLANK_AUDIO]", "", "...", "♪♪"]:
        r = clean_asr_text(s)
        assert r.action == "drop", s
    assert "empty" in clean_asr_text("").flags
    assert "likely_hallucination" in clean_asr_text("Thank you.").flags


def test_hallucination_phrase_inside_a_request_is_kept():
    r = clean_asr_text("thank you, can you call my mother")
    assert r.action == "respond" and r.text.startswith("thank you")


def test_decoder_loops_collapsed():
    words, ch = collapse_repeats("set a timer set a timer set a timer for ten minutes".split())
    assert ch and " ".join(words) == "set a timer for ten minutes"
    r = clean_asr_text("I want I want I want to go home")
    assert r.text == "I want to go home" and r.low_confidence
    r = clean_asr_text("no no no no")
    assert r.text == "no"


def test_normal_double_word_kept():
    r = clean_asr_text("that is very very good")
    assert r.text == "that is very very good" and "collapsed_repeats" not in r.flags


def test_short_and_lossy_are_low_confidence():
    assert clean_asr_text("help").low_confidence
    r = clean_asr_text("how far is the moon from here", loss_ratio=0.08)
    assert r.low_confidence and "audio_loss" in r.flags
    assert not clean_asr_text("how far is the moon from here", loss_ratio=0.01).low_confidence
    assert clean_asr_text("how far is the moon from here", reliable=False).low_confidence


def test_command_snapping():
    cs = CommandSet(["turn off the lights", "turn on the lights", "call my mother", "what time is it"])
    assert cs.snap("turn of the lights").command == "turn off the lights"
    assert cs.snap("Turn on the lights.").command == "turn on the lights"
    assert cs.snap("call my brother").command == "call my mother"   # close enough: one word
    assert cs.snap("tell me a joke about cats") is None
    assert cs.best("what time is it").score == 1.0


def test_command_file(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("# comment\n\nyes\nno\n")
    assert CommandSet.from_file(f).commands == ["yes", "no"]


def test_wer_normalizes_numbers():
    from invisitalk.metrics import number_words, wer
    assert number_words(384000) == "three hundred eighty four thousand"
    assert wer("a high of twenty degrees", "A high of 20 degrees.") == 0
    assert wer("three hundred eighty four thousand kilometers", "384,000 kilometers") == 0
    assert wer("one two three", "one three") == 1 / 3


def test_arithmetic_is_not_a_decoder_loop():
    for q in ("what is 5 times 5 times 5", "2 plus 2 plus 2", "what is 50% of 50% of 200"):
        r = clean_asr_text(q)
        assert r.text == q and "collapsed_repeats" not in r.flags
    r = clean_asr_text("what is 5 times 5 what is 5 times 5 what is 5 times 5")
    assert r.text == "what is 5 times 5" and "collapsed_repeats" in r.flags


def test_a_sum_written_with_signs_is_a_request():
    assert clean_asr_text("67 + 88").action == "respond"
    assert clean_asr_text("...").action == "drop"
    assert clean_asr_text("- 12 -").action == "drop"
