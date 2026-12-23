"""Text normalisation, WER, and closed-set command matching."""

from __future__ import annotations

import re

import jiwer
from rapidfuzz import fuzz, process

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _num_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + _num_to_words(rest))
    return str(n)


_CONTRACTIONS = {
    "they're": "they are", "you're": "you are", "we're": "we are", "i'm": "i am",
    "it's": "it is", "that's": "that is", "what's": "what is", "let's": "let us",
    "don't": "do not", "can't": "cannot", "won't": "will not", "isn't": "is not",
    "i'll": "i will", "i've": "i have", "you'll": "you will",
}


def normalize(text: str) -> str:
    t = text.lower()
    t = t.replace("\u2019", "'")
    t = t.replace("&", " and ").replace("%", " percent").replace("+", " plus ")
    for a, b in _CONTRACTIONS.items():
        t = re.sub(rf"\b{a}\b", b, t)
    t = re.sub(r"\b(\d+)\s*(?:°|degrees?)", r"\1 degrees", t)
    t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", t)  # ordinals: rough, rare in our text
    t = re.sub(r"\d+", lambda m: _num_to_words(int(m.group())), t)
    t = t.replace("'", "").replace("’", "")
    t = re.sub(r"[^a-z ]+", " ", t)
    t = t.replace("okay", "ok")
    t = re.sub(r"\bcenter\b", "centre", t)  # Whisper .en tends to spell US English
    return re.sub(r"\s+", " ", t).strip()


def collapse_repeats(hyp: str) -> str:
    """Drop Whisper's looping repeats ("Open the camera. Open the camera. Open the")."""
    words = normalize(hyp).split()
    for n in range(1, len(words) // 2 + 1):
        head = words[:n]
        if all(words[i:i + n] == head[:len(words[i:i + n])] for i in range(n, len(words), n)):
            return " ".join(head)
    return " ".join(words)


def wer(refs: list[str], hyps: list[str]) -> float:
    r = [normalize(x) for x in refs]
    h = [normalize(x) or "<empty>" for x in hyps]
    return float(jiwer.wer(r, h))


def snap_to_command(hyp: str, commands: list[str]) -> tuple[str, float]:
    """Nearest command by normalised Levenshtein similarity (0-100).

    The paper says decoded text is matched to the closest command by string
    similarity; the exact metric is not given, so this is a GUESS (rapidfuzz ratio).
    """
    choices = [normalize(c) for c in commands]
    match, score, idx = process.extractOne(collapse_repeats(hyp), choices, scorer=fuzz.ratio)
    return commands[idx], float(score)
