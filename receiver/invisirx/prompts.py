"""Prompt sets for data collection: what the speaker is asked to mouth, and the label it gets.

A prompt set is a UTF-8 text file:

    # kind: question            <- header directives (optional): kind, chunk_words
    What is 12 times 7?         <- one prompt per line
    # any other line starting with # is a comment

With `# kind: passage`, the file holds paragraphs separated by blank lines.
Each paragraph is split into short chunks (`chunk_words`, default 10) at
sentence and clause boundaries, and the chunks are recorded in reading order.
Any text file can be used the same way (`collect --passage notes.txt`), which
is how your own study material becomes training data.

Prompt ids are a hash of the set name and the text, so they stay the same when
lines are added, removed or reordered. The label is exactly the displayed text,
written the way Whisper writes (digits, normal punctuation), so it can be used
as the fine-tuning target without conversion.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

BUILTIN_DIR = Path(__file__).resolve().parents[1] / "prompts"
KINDS = ("word", "command", "question", "sentence", "passage")


@dataclass(frozen=True)
class Prompt:
    id: str            # stable: <set>:<hash of text> (passages: <set>:<paragraph hash>.<chunk number>)
    set: str
    kind: str
    text: str          # shown on screen and used as the label
    group: str | None = None    # passage id for chunks, so a whole passage stays in one split
    position: int = 0           # chunk number inside its passage
    of: int = 1                 # chunks in that passage

    @property
    def words(self) -> int:
        return len(self.text.split())


def _h(s: str, n: int = 8) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def clean_text(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip()


_SENT = re.compile(r"(?<=[.!?;:])\s+")
_CLAUSE = re.compile(r"(?<=,)\s+|\s+(?=\b(?:but|because|which|while|when|where|although|unless)\b)")


def chunk_paragraph(paragraph: str, max_words: int = 10, min_words: int = 3) -> list[str]:
    """Split a paragraph into speakable chunks of at most about `max_words` words.

    Sentences first, then clauses (commas and a few conjunctions), then a hard split.
    A sentence up to `max_words + slack` words is kept whole rather than broken in an
    awkward place. Very short pieces are merged into their neighbour, so no chunk is a
    lone word unless the paragraph is one.
    """
    slack = 3
    words_of = lambda s: len(s.split())  # noqa: E731
    pieces: list[str] = []
    for sent in _SENT.split(clean_text(paragraph)):
        if not sent:
            continue
        if words_of(sent) <= max_words + slack:
            pieces.append(sent)
            continue
        cur = ""
        for clause in [c for c in _CLAUSE.split(sent) if c]:
            cand = f"{cur} {clause}".strip()
            if words_of(cand) <= max_words + slack or not cur:
                cur = cand
            else:
                pieces.append(cur)
                cur = clause
            while words_of(cur) > max_words:  # one clause still too long: hard split
                w = cur.split()
                pieces.append(" ".join(w[:max_words]))
                cur = " ".join(w[max_words:])
        if cur:
            pieces.append(cur)
    # merge tiny pieces into the previous one (or the next, at the start)
    out: list[str] = []
    for p in pieces:
        if out and (words_of(p) < min_words or words_of(out[-1]) < min_words) and \
                words_of(out[-1]) + words_of(p) <= max_words + min_words:
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def parse_prompt_file(path: Path, name: str | None = None, kind: str | None = None,
                      chunk_words: int | None = None) -> list[Prompt]:
    path = Path(path)
    name = name or path.stem
    lines = path.read_text(encoding="utf-8").splitlines()
    directives: dict[str, str] = {}
    body: list[str] = []
    for ln in lines:
        m = re.match(r"^#\s*(kind|chunk_words)\s*:\s*(\S+)\s*$", ln.strip())
        if m:
            directives[m.group(1)] = m.group(2)
        elif ln.strip().startswith("#"):
            continue
        else:
            body.append(ln)
    kind = kind or directives.get("kind", "sentence")
    if kind not in KINDS:
        raise ValueError(f"{path}: unknown kind {kind!r} (use one of {', '.join(KINDS)})")
    chunk_words = chunk_words or int(directives.get("chunk_words", 10))
    prompts: list[Prompt] = []
    seen: set[str] = set()
    if kind == "passage":
        paras, cur = [], []
        for ln in body + [""]:
            if ln.strip():
                cur.append(ln.strip())
            elif cur:
                paras.append(" ".join(cur))
                cur = []
        for para in paras:
            gid = f"{name}:{_h(clean_text(para))}"
            if gid in seen:
                continue
            seen.add(gid)
            chunks = chunk_paragraph(para, chunk_words)
            for i, c in enumerate(chunks):
                prompts.append(Prompt(f"{gid}.{i + 1:02d}", name, "passage", c, gid, i + 1, len(chunks)))
    else:
        for ln in body:
            t = clean_text(ln)
            if not t:
                continue
            pid = f"{name}:{_h(t)}"
            if pid in seen:
                continue
            seen.add(pid)
            prompts.append(Prompt(pid, name, kind, t))
    return prompts


def builtin_sets() -> dict[str, Path]:
    return {p.stem: p for p in sorted(BUILTIN_DIR.glob("*.txt"))}


def load_sets(names: list[str], passages: list[Path] | None = None, chunk_words: int | None = None) -> list[Prompt]:
    """Built-in set names or paths to prompt files; `passages` are free text files to chunk."""
    available = builtin_sets()
    out: list[Prompt] = []
    for n in names:
        p = Path(n)
        if n in available:
            out += parse_prompt_file(available[n], chunk_words=chunk_words)
        elif p.exists():
            out += parse_prompt_file(p, chunk_words=chunk_words)
        else:
            raise FileNotFoundError(f"no prompt set {n!r}; built-in sets: {', '.join(available)}")
    for p in passages or []:
        out += parse_prompt_file(Path(p), kind="passage", chunk_words=chunk_words)
    return out
