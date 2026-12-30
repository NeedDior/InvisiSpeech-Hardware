"""Optional fixed command vocabulary.

The InvisiSpeech paper's 91.5% accuracy is for a closed set of 50 commands, not open
sentences. With a command file, a transcript close enough to one command is replaced
by that command before the LLM sees it, which absorbs many small ASR errors
("turn of the lights" -> "turn off the lights"). Matching is word-level edit distance
plus a character-level ratio, so word order and spelling both count.

File format: one command per line; blank lines and lines starting with # are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .metrics import word_edit_distance as _word_edit_distance
from .textclean import normalize_key




@dataclass
class Match:
    command: str
    score: float  # 0..1, 1 = identical after normalization


class CommandSet:
    def __init__(self, commands: list[str], threshold: float = 0.75):
        self.commands = [c.strip() for c in commands if c.strip()]
        self._keys = [normalize_key(c) for c in self.commands]
        self.threshold = threshold

    @classmethod
    def from_file(cls, path: Path, threshold: float = 0.75) -> "CommandSet":
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls([ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")], threshold)

    def score(self, text: str, key: str) -> float:
        a, b = normalize_key(text), key
        wa, wb = a.split(), b.split()
        w = 1.0 - _word_edit_distance(wa, wb) / max(len(wa), len(wb), 1)
        c = SequenceMatcher(None, a, b).ratio()
        return 0.5 * w + 0.5 * c

    def best(self, text: str) -> Match | None:
        if not self.commands:
            return None
        scores = [self.score(text, k) for k in self._keys]
        i = max(range(len(scores)), key=scores.__getitem__)
        return Match(self.commands[i], scores[i])

    def snap(self, text: str) -> Match | None:
        """The closest command if it clears the threshold, else None."""
        m = self.best(text)
        return m if m and m.score >= self.threshold else None
