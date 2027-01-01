"""Turns the recordings made by `invisirx collect` into training items.

The split is the collector's own (by prompt), so no test question is ever trained on, in any mode.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from invisirx import dataset as dsm
from invisirx.session import read_wav
from invisirx.transcribe import MAX_PIECE_S, to_whisper_input
from invisirx.whisper_scored import MAX_SAMPLES, TAIL_SAMPLES, log_mel, mel_filters

from .tokenizer import Tokenizer

FRAME = 320                 # 16 kHz samples per encoder frame (20 ms)
_FILTERS = mel_filters()


@dataclass
class Item:
    take_id: str
    prompt_id: str
    mode: str
    text: str
    tokens: list[int]
    mel: np.ndarray         # (80, 2 * frames), exactly what the receiver computes, silent tail included
    speech: int             # encoder frames before the silent tail

    @property
    def frames(self) -> int:
        return self.mel.shape[1] // 2


def features(pcm: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    x = to_whisper_input(pcm, rate)[:MAX_SAMPLES]
    speech = max(1, len(x) // FRAME)
    x = np.pad(x, (0, min(TAIL_SAMPLES, MAX_SAMPLES - len(x))))
    mel = log_mel(x, _FILTERS)
    return mel[:, :mel.shape[1] // 2 * 2], speech


def load_items(root: Path, split: str, modes: tuple[str, ...], tok: Tokenizer, include_simulated: bool = False,
               max_prompts: int | None = None) -> list[Item]:
    """Accepted takes of one split. `max_prompts` keeps the first N prompts in a fixed random order."""
    ds = dsm.load(root)
    takes = [t for t in sorted(ds.accepted(), key=lambda t: t["take_id"])
             if dsm.split_of(t) == split and t["mode"] in modes and (include_simulated or not t.get("simulated"))
             and t.get("duration_s", 0) <= MAX_PIECE_S]
    if max_prompts is not None:
        ids = sorted({t["prompt_id"] for t in takes})
        keep = {ids[i] for i in np.random.default_rng(0).permutation(len(ids))[:max_prompts]}
        takes = [t for t in takes if t["prompt_id"] in keep]
    out = []
    for t in takes:
        pcm, rate = read_wav(ds.root / t["wav"])
        mel, speech = features(pcm, rate)
        out.append(Item(t["take_id"], t["prompt_id"], t["mode"], t["text"], tok.encode(t["text"]), mel, speech))
    return out


def by_prompt(items: list[Item]) -> dict[str, list[int]]:
    d = defaultdict(list)
    for i, it in enumerate(items):
        d[it.prompt_id].append(i)
    return d
