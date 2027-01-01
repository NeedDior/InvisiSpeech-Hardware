"""Text -> Whisper token ids, from the tokens file that ships with the ONNX models.

The English models use GPT-2's byte-pair encoding. A piece's id is also its merge rank, so the
file is all that is needed: start from single bytes and keep joining the pair with the lowest id.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

# GPT-2's split pattern, with \p{L} and \p{N} written for the standard re module.
_SPLIT = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class Tokenizer:
    def __init__(self, tokens_file: Path):
        self.pieces: dict[int, bytes] = {}
        for line in Path(tokens_file).read_text(encoding="utf-8").splitlines():
            piece, _, number = line.rpartition(" ")
            self.pieces[int(number)] = base64.b64decode(piece)
        self.ids = {b: i for i, b in self.pieces.items()}

    def _bpe(self, word: bytes) -> list[int]:
        parts = [bytes([b]) for b in word]
        while len(parts) > 1:
            ranks = [self.ids.get(a + b) for a, b in zip(parts, parts[1:])]
            known = [r for r in ranks if r is not None]
            if not known:
                break
            i = ranks.index(min(known))
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.ids[p] for p in parts]

    def encode(self, text: str) -> list[int]:
        """Ids for a transcript, with the leading space Whisper writes before the first word."""
        out = []
        for m in _SPLIT.finditer(" " + text.strip()):
            out += self._bpe(m.group().encode("utf-8"))
        return out

    def decode(self, ids) -> str:
        return b"".join(self.pieces.get(int(i), b"") for i in ids).decode("utf-8", "ignore").strip()
