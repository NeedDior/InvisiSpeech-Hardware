"""Is the trained model really better? Same test takes, same engine as the receiver, with an honest margin."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from invisirx import dataset as dsm


def transcribe_split(root: Path, model: str, models_dir: Path, split: str | None, modes, include_simulated: bool,
                     threads: int = 4) -> list[dict]:
    from invisirx.whisper_scored import ScoredWhisper
    tr = ScoredWhisper(model, models_dir, num_threads=threads)
    return dsm.evaluate(dsm.load(root), tr.transcribe, split=split, modes=modes,
                        include_simulated=include_simulated)["rows"]


def _errors(row: dict) -> tuple[int, int]:
    r, h = dsm.normalize(row["ref"]).split(), dsm.normalize(row["hyp"]).split()
    return dsm.edit_distance(r, h), len(r)


def summarise(before: list[dict], after: list[dict], reps: int = 2000) -> dict:
    """Word error rates and a 95% range for the change, resampling whole prompts (takes of one are not independent)."""
    if [r["take_id"] for r in before] != [r["take_id"] for r in after]:
        raise ValueError("the two runs cover different takes")
    if not before:
        raise ValueError("no test takes: record more prompts, or check --modes")
    groups = defaultdict(lambda: np.zeros(3))
    for a, b in zip(before, after):
        (ea, n), (eb, _) = _errors(a), _errors(b)
        groups[a["ref"]] += (ea, eb, n)
    g = np.array(list(groups.values()))
    rng = np.random.default_rng(0)
    s = g[rng.integers(0, len(g), (reps, len(g)))].sum(1)
    change = (s[:, 1] - s[:, 0]) / s[:, 2]
    t = g.sum(0)
    lo, hi = np.percentile(change, [2.5, 97.5])
    exact = [np.mean([dsm.normalize(r["ref"]) == dsm.normalize(r["hyp"]) for r in rows]) for rows in (before, after)]
    return {"takes": len(before), "prompts": len(g), "wer_before": t[0] / t[2], "wer_after": t[1] / t[2],
            "change": (t[1] - t[0]) / t[2], "change_low": float(lo), "change_high": float(hi),
            "exact_before": float(exact[0]), "exact_after": float(exact[1])}


def verdict(s: dict) -> str:
    if s["change_high"] < 0:
        return "Better on questions it never saw."
    if s["change_low"] > 0:
        return "Worse on questions it never saw. Keep the plain model."
    return "No clear difference yet. Keep the plain model, or record more prompts and train again."


def show(s: dict) -> str:
    p = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    return (f"{s['takes']} takes of {s['prompts']} prompts\n"
            f"wrong words   {p(s['wer_before'])} -> {p(s['wer_after'])}   "
            f"(change {100 * s['change']:+.1f} points, 95% range {100 * s['change_low']:+.1f} to {100 * s['change_high']:+.1f})\n"
            f"exactly right {p(s['exact_before'])} -> {p(s['exact_after'])}\n{verdict(s)}")
