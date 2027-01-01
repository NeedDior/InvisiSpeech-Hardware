"""Cleanup and quality checks for noisy, partial ASR text.

Whisper on degraded audio fails in a few typical ways, and each has a fix here:

* non-speech tags such as ``[BLANK_AUDIO]``, ``(music)``, ``*sighs*`` or ``♪``: removed;
* stock phrases it invents on silence or noise ("Thank you.", "Thanks for watching!"):
  the turn is dropped when that phrase is all there is;
* decoder loops ("I want I want I want to go"): repeated runs collapsed to one;
* very short or empty output: dropped, or flagged as low confidence.

The result says what was changed (``flags``) and what to do next (``action``):
``respond`` normally, ``respond`` with ``low_confidence`` set (the LLM is told the
text may be wrong and asks a short confirming question when the meaning is unclear),
or ``drop`` (nothing worth answering; the pipeline stays silent or says it missed it).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Bracketed or starred non-speech annotations Whisper emits.
_TAG_RE = re.compile(r"\[[^\]]{0,40}\]|\([^)]{0,40}\)|\*[^*]{0,40}\*|<\|[^|]{0,40}\|>|[♪♫]+")
# Whole-utterance phrases Whisper is known to invent on silence and noise. Matched after
# normalization (lower case, no punctuation), and only when they are the entire text.
HALLUCINATIONS = frozenset({
    "", "you", "thank you", "thank you very much", "thanks", "thanks for watching",
    "thank you for watching", "thanks for watching and see you next time", "bye", "bye bye",
    "please subscribe", "subscribe", "like and subscribe", "so", "uh", "um", "hmm", "mm", "oh",
    "the end", "subtitles by the amaraorg community", "okay", "i", "a",
})
# A repeated run made only of these is arithmetic ("five times five times five"), not a decoder loop.
_MATH_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million "
    "billion point half third quarter plus minus times over x multiplied divided by percent of squared cubed".split())
# "67 + 88": Whisper sometimes writes a spoken sum with signs only. It is a request, not noise.
_SUM_RE = re.compile(r"\d\s*[-+*/×÷^−]\s*\d")
# Below this many words the text alone rarely carries a clear request.
SHORT_WORDS = 2


@dataclass
class CleanResult:
    raw: str
    text: str                       # cleaned text to send on
    action: str                     # "respond" or "drop"; the pipeline can change it to "no_command" or "unsure"
    low_confidence: bool = False
    flags: list[str] = field(default_factory=list)
    loss_ratio: float | None = None  # audio lost on the BLE link, from the receiver
    snapped_from: str | None = None  # set when a command list replaced the text

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def normalize_key(text: str) -> str:
    """Lower case, ASCII-folded, punctuation removed, single spaces."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-z0-9' ]+", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _is_arithmetic(key: list[str]) -> bool:
    return all(w in _MATH_WORDS or re.fullmatch(r"[\d ]+", w) for w in key)


def collapse_repeats(words: list[str], max_n: int = 6) -> tuple[list[str], bool]:
    """Collapse immediate repeats of any 1..max_n word sequence ("a b a b a b" -> "a b").

    A single repeat of one word ("very very") is normal speech and kept; a run of
    three or more, or any repeated multi-word phrase, is treated as a decoder loop.
    Runs of numbers and operators are kept: "2 plus 2 plus 2" must not become "2 plus 2".
    """
    changed = False
    out = list(words)
    for n in range(max_n, 0, -1):
        i = 0
        res: list[str] = []
        while i < len(out):
            chunk = out[i:i + n]
            key = [normalize_key(w) for w in chunk]
            j = i + n
            reps = 1
            while len(chunk) == n and [normalize_key(w) for w in out[j:j + n]] == key:
                j += n
                reps += 1
            if reps >= (3 if n == 1 else 2) and all(key) and (n == 1 or len(set(key)) > 1) \
                    and not _is_arithmetic(key):
                res.extend(chunk)
                i = j
                changed = True
            else:
                res.append(out[i])
                i += 1
        out = res
    return out, changed


def clean_asr_text(raw: str, loss_ratio: float | None = None, reliable: bool | None = None,
                   unreliable_loss: float = 0.05) -> CleanResult:
    flags: list[str] = []
    t = unicodedata.normalize("NFC", raw or "")
    t2 = _TAG_RE.sub(" ", t)
    if t2 != t:
        flags.append("removed_tags")
    t2 = re.sub(r"\s+", " ", t2).strip(" \t\n-–—…,;:")
    words, looped = collapse_repeats(t2.split())
    if looped:
        flags.append("collapsed_repeats")
    text = " ".join(words)
    key = normalize_key(text)

    res = CleanResult(raw=raw, text=text, action="respond", flags=flags, loss_ratio=loss_ratio)
    if key in HALLUCINATIONS:
        flags.append("empty" if not key else "likely_hallucination")
        res.action = "drop"
        return res
    if not re.search(r"[A-Za-z]", text) and not _SUM_RE.search(text):
        flags.append("no_words")
        res.action = "drop"
        return res
    if len(key.split()) <= SHORT_WORDS:
        flags.append("very_short")
        res.low_confidence = True
    if looped:
        res.low_confidence = True
    if reliable is False or (loss_ratio is not None and loss_ratio > unreliable_loss):
        flags.append("audio_loss")
        res.low_confidence = True
    return res
