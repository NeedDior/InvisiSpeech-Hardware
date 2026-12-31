import pytest

from invisitalk.numwords import spell_out_numbers
from invisitalk.speech import text_for_speech


@pytest.mark.parametrize("text,said", [
    ("The answer is 250.", "The answer is two hundred fifty."),
    ("It is -63.", "It is minus sixty three."),
    ("1,734,500", "one million seven hundred thirty four thousand five hundred"),
    ("17.25 dollars", "seventeen point two five dollars"),
    ("$17.20", "seventeen dollars and twenty cents"),
    ("35% of 200, right?", "thirty five percent of two hundred, right?"),
    ("0.05", "zero point zero five"),
])
def test_numbers_become_words(text, said):
    assert spell_out_numbers(text) == said


@pytest.mark.parametrize("text", ["3/4", "at 9:30", "the 21st", "10-20", "code 007", "v1.2.3", "B12", "1" * 20])
def test_other_digits_are_left_alone(text):
    assert spell_out_numbers(text) == text


def test_replies_reach_the_voice_as_words():
    assert text_for_speech("**478** eggs") == "four hundred seventy eight eggs"
