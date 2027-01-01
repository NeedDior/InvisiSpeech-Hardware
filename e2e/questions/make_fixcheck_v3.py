#!/usr/bin/env python3
"""Forty questions written after the 2026-12-28 fixes, to check them on words and numbers not seen before."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMS = [("342 plus 519", 861), ("807 minus 268", 539), ("640 divided by 16", 40), ("125 times 24", 3000),
        ("915 plus 186", 1101), ("731 minus 450", 281), ("20 percent of 385", 77), ("230 times 14", 3220),
        ("1450 plus 725", 2175), ("999 minus 333", 666)]
PAST = [("swim", "swam"), ("buy", "bought"), ("eat", "ate"), ("think", "thought"), ("break", "broke"),
        ("sing", "sang"), ("run", "ran"), ("wear", "wore"), ("throw", "threw"), ("find", "found")]
PLURAL = [("mouse", "mice"), ("foot", "feet"), ("wolf", "wolves"), ("baby", "babies"), ("person", "people"), ("man", "men")]
SPELL = ["separate", "friend", "February", "weird", "business"]
OPPOSITE = [("generous", ["selfish", "stingy", "mean", "greedy", "miserly"]), ("ascend", ["descend"]),
            ("guilty", ["innocent"]), ("noisy", ["quiet", "silent"]), ("accept", ["reject", "refuse", "decline"])]
MEANING = [("exhausted", ["tired", "fatigue", "worn out", "no energy", "drained"]), ("enormous", ["large", "huge", "big"]),
           ("humble", ["modest", "not proud", "low"]), ("rapid", ["fast", "quick"])]


def main():
    rows = [{"category": "math_arithmetic", "prompt": f"what is {t}", "answer_number": float(a), "tolerance": 0.01}
            for t, a in SUMS]
    rows += [{"category": "english_grammar", "prompt": f"what is the past tense of {w}", "accept": [rf"\b{a}\b"]} for w, a in PAST]
    rows += [{"category": "english_grammar", "prompt": f"what is the plural of {w}", "accept": [rf"\b{a}\b"]} for w, a in PLURAL]
    rows += [{"category": "english_spelling", "prompt": f"how do you spell {w}", "spell": w.lower()} for w in SPELL]
    rows += [{"category": "english_vocabulary", "prompt": f"what is the opposite of {w}", "accept": a} for w, a in OPPOSITE]
    rows += [{"category": "english_definition", "prompt": f"what does {w} mean", "accept": a} for w, a in MEANING]
    rows = [{"id": f"f{i:03d}", **r} for i, r in enumerate(rows)]
    old = {json.loads(x)["prompt"] for x in (HERE / "heldout_v2.jsonl").read_text().splitlines()}
    assert len(rows) == 40 and not old & {r["prompt"] for r in rows}
    (HERE / "fixcheck_v3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
