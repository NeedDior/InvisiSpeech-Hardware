#!/usr/bin/env python3
"""Writes heldout_v2.jsonl: 150 questions that no part of the system was tuned on.

    python make_heldout_v2.py

80 math questions with answers computed here, 70 English questions with written answers. None of
them appears in responder/eval/math_english_v1.jsonl or long_v1.jsonl. Keep it held out: do not
change prompts, cleanup rules or thresholds because of single questions in this file.
"""

import json
from pathlib import Path

rows = []


def math(cat, prompt, answer, tol=0.01):
    rows.append({"id": f"{cat[0]}{len(rows):03d}", "category": f"math_{cat}", "prompt": prompt,
                 "answer_number": round(float(answer), 4), "tolerance": tol})


def eng(cat, prompt, **answer):
    rows.append({"id": f"{cat[0]}{len(rows):03d}", "category": f"english_{cat}", "prompt": prompt, **answer})


# ---- 40 plain arithmetic
for a, b in [(14, 12), (23, 7), (45, 16), (31, 29), (8, 125), (64, 15), (112, 9), (250, 36)]:
    math("arithmetic", f"what is {a} times {b}", a * b)
for a, b in [(478, 256), (1290, 845), (67, 88), (3150, 975), (19, 134), (705, 296)]:
    math("arithmetic", f"what is {a} plus {b}", a + b)
for a, b in [(500, 163), (92, 47), (2000, 875), (341, 159), (1010, 220), (75, 38)]:
    math("arithmetic", f"what is {a} minus {b}", a - b)
for a, b in [(96, 8), (135, 9), (1000, 16), (77, 4), (360, 15), (54, 12)]:
    math("arithmetic", f"what is {a} divided by {b}", a / b)
for p, n in [(20, 45), (35, 200), (8, 150), (75, 64), (12, 90), (60, 85)]:
    math("arithmetic", f"what is {p} percent of {n}", p * n / 100)
for n, r in [(81, 9), (225, 15), (400, 20)]:
    math("arithmetic", f"what is the square root of {n}", r)
for q, r in [("what is 13 squared", 169), ("what is 4 cubed", 64), ("what is 3 to the power of 5", 243),
             ("what is half of 98", 49), ("what is a third of 126", 42)]:
    math("arithmetic", q, r)

# ---- 40 word problems
for q, r in [
    ("a book costs 18 dollars and I buy four of them how much is that", 72),
    ("I run 3 kilometers every day how far do I run in two weeks", 42),
    ("a pizza is cut into 8 slices and we eat 5 how many slices are left", 3),
    ("how many hours are in five days", 120),
    ("how many centimeters are in 2.5 meters", 250),
    ("a car uses 6 liters of fuel per 100 kilometers how many liters does it need for 350 kilometers", 21),
    ("what is the area of a square with sides of 9 meters", 81),
    ("what is the perimeter of a square with sides of 14 centimeters", 56),
    ("what is the area of a triangle with a base of 10 and a height of 7", 35),
    ("what is the volume of a box that is 4 by 5 by 6 centimeters", 120),
    ("a jacket costs 60 dollars and is 25 percent off what is the new price", 45),
    ("a phone costs 300 dollars plus 10 percent tax what is the total", 330),
    ("share 84 sweets equally between six children how many does each child get", 14),
    ("I have 100 dollars and buy two shirts for 27 dollars each how much is left", 46),
    ("a bus leaves with 40 people 12 get off and 7 get on how many are on the bus", 35),
    ("what is the average of 10, 20 and 45", 25),
    ("what is the average of 8 and 15", 11.5),
    ("solve x plus 9 equals 24", 15), ("solve 5x equals 65", 13), ("solve 2x minus 4 equals 10", 7),
    ("if 3 pens cost 4.50 dollars how much does one pen cost", 1.5),
    ("how many seconds are in 12 minutes", 720), ("how many days are in 9 weeks", 63),
    ("how many grams are in 3.2 kilograms", 3200),
    ("a recipe for 4 people needs 300 grams of flour how much flour do I need for 6 people", 450),
    ("a train goes 90 kilometers an hour how far does it go in two and a half hours", 225),
    ("a cyclist rides 45 kilometers in 3 hours what is the average speed", 15),
    ("Anna has 15 marbles and Ben has twice as many how many do they have together", 45),
    ("two angles of a triangle are 50 and 60 degrees what is the third angle", 70),
    ("what is the diameter of a circle with a radius of 13 centimeters", 26),
    ("a class has 12 boys and 18 girls what percent of the class are girls", 60),
    ("I save 15 dollars every week how many weeks until I have 180 dollars", 12),
    ("a movie starts at 7 and lasts 135 minutes how many minutes after 9 does it end", 15),
    ("what number is 5 more than twice 11", 27),
    ("a rope of 20 meters is cut into pieces of 2.5 meters how many pieces are there", 8),
    ("the temperature was minus 4 degrees and rose by 11 degrees what is it now", 7),
    ("a dozen eggs cost 3.60 dollars how much does one egg cost", 0.3),
    ("a tank holds 500 liters and is 40 percent full how many liters are in it", 200),
    ("I read 24 pages a day how many days do I need for a book of 312 pages", 13),
    ("what is 2000 dollars after one year at 5 percent interest", 2100),
]:
    math("word", q, r)

# ---- 70 English
for w in ["beautiful", "receive", "government", "calendar", "believe", "restaurant", "knowledge", "tomorrow",
          "address", "beginning", "library", "neighbor"]:
    eng("spelling", f"how do you spell {w}", spell=w)
for w, acc in [
    ("abundant", ["plenty", "plentiful", "large", "lots", "more than enough", "great"]),
    ("reluctant", ["unwilling", "hesitant", "not want", "unsure"]), ("fragile", ["easily brok", "breakable", "delicate", "weak"]),
    ("ancient", ["old", "long ago", "distant past"]), ("transparent", ["see through", "see-through", "clear", "light"]),
    ("inevitable", ["avoid", "certain", "unavoidable", "bound to"]), ("diligent", ["hard", "careful", "steady", "effort"]),
    ("obsolete", ["no longer", "out of date", "outdated", "old"]), ("candid", ["honest", "frank", "open", "truthful"]),
    ("vivid", ["bright", "clear", "strong", "intense"]), ("scarce", ["rare", "short supply", "not enough", "limited", "hard to find", "insufficient"]),
    ("hostile", ["unfriendly", "aggressive", "enemy", "opposed"]), ("concise", ["short", "brief", "few words"]),
    ("gradual", ["slow", "little by little", "over time", "step", "small"]),
]:
    eng("definition", f"what does {w} mean", accept=acc)
for v, past in [("bring", "brought"), ("teach", "taught"), ("fly", "flew"), ("begin", "began"), ("choose", "chose"),
                ("write", "wrote"), ("catch", "caught"), ("drive", "drove")]:
    eng("grammar", f"what is the past tense of {v}", accept=[rf"\b{past}\b"])
for n, pl in [("child", "children"), ("tooth", "teeth"), ("knife", "knives"), ("city", "cities"),
              ("woman", "women"), ("leaf", "leaves")]:
    eng("grammar", f"what is the plural of {n}", accept=[rf"\b{pl}\b"])
for q, acc in [
    ("is it much water or many water", [r"\bmuch\b(?! or)"]),
    ("correct this sentence she don't like coffee", [r"she (doesn't|does not) like"]),
    ("correct this sentence I have went to London", [r"i have (gone|been)|i went"]),
    ("correct this sentence there is many people here", [r"there are many"]),
    ("do you say an hour or a hour", [r"\ban hour\b(?! or)"]),
    ("what is the comparative of good", [r"\bbetter\b"]),
    ("what is the superlative of bad", [r"\bworst\b"]),
    ("in the sentence I am better blank you is it then or than", [r"\bthan\b"]),
]:
    eng("grammar", q, accept=acc)
for w, acc in [("big", ["large", "huge", "enormous", "great", "sizable", "massive", "giant"]),
               ("smart", ["clever", "intelligent", "bright", "brilliant"]), ("begin", ["start", "commence", "initiate"]),
               ("angry", ["mad", "furious", "irate", "annoyed", "upset"]), ("quick", ["fast", "rapid", "swift", "speedy"]),
               ("afraid", ["scared", "frightened", "fearful", "terrified"]), ("difficult", ["hard", "challenging", "tough"]),
               ("important", ["significant", "crucial", "vital", "essential", "critical"])]:
    eng("vocabulary", f"give me a synonym for {w}", accept=acc)
for w, acc in [("ancient", ["modern", "new", "recent"]), ("expand", ["shrink", "contract", "reduce"]),
               ("victory", ["defeat", "loss"]), ("arrive", ["leave", "depart"]), ("shallow", ["deep"]),
               ("polite", ["rude", "impolite"]), ("borrow", ["lend", "return"]), ("increase", ["decrease", "reduce", "decline"]),
               ("permanent", ["temporary"]), ("brave", ["coward", "afraid", "fearful", "timid"]),
               ("full", ["empty"]), ("success", ["failure"]), ("cheap", ["expensive", "costly", "pricey"]),
               ("maximum", ["minimum"])]:
    eng("vocabulary", f"what is the opposite of {w}", accept=acc)

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    old = {json.loads(x)["prompt"].lower().rstrip("?") for x in
           (here.parents[1] / "responder" / "eval" / "math_english_v1.jsonl").read_text().splitlines()}
    assert not old & {r["prompt"].lower() for r in rows} and len({r["prompt"] for r in rows}) == len(rows)
    (here / "heldout_v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = sum(r["category"].startswith("math") for r in rows)
    print(len(rows), "questions,", n, "math,", len(rows) - n, "English")
