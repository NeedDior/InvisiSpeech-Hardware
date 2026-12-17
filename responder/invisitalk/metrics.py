"""Word error rate with light normalization (Whisper writes "20", TTS input says "twenty")."""

from __future__ import annotations

import re

from .textclean import normalize_key

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
        "fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= div:
            rest = n % div
            return f"{number_words(n // div)} {name}" + (f" {number_words(rest)}" if rest else "")
    raise AssertionError


def normalize_for_wer(text: str) -> list[str]:
    t = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    t = re.sub(r"\d+", lambda m: f" {number_words(int(m.group()))} " if len(m.group()) < 10 else m.group(), t)
    t = t.replace("-", " ")
    return [w for w in normalize_key(t).replace(" and ", " ").split() if w != "and"]


def word_edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize_for_wer(ref), normalize_for_wer(hyp)
    return word_edit_distance(r, h) / max(len(r), 1)
