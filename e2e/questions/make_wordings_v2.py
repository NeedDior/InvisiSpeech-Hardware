#!/usr/bin/env python3
"""Two other ways to ask the 64 held-out English questions that hang on one key word.

`longer` adds words that carry no hint. `context` puts the key word in an everyday phrase.
The phrases were written before any of them was tested. Writes heldout_v2_wordings.jsonl.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATTERNS = [
    (r"how do you spell (\w+)", "can you please tell me how to spell the word {w}"),
    (r"what does (\w+) mean", "can you please tell me what the word {w} means"),
    (r"what is the (past tense|plural|comparative|superlative) of (\w+)", "can you please tell me what the {k} of the word {w} is"),
    (r"give me a synonym for (\w+)", "can you please tell me another word that means the same as {w}"),
    (r"what is the (opposite) of (\w+)", "can you please tell me what the {k} of the word {w} is"),
]
CONTEXT = {
    "beautiful": "a beautiful sunset", "receive": "receive a letter", "government": "the government of a country",
    "calendar": "a calendar on the wall", "believe": "believe a story", "restaurant": "eat at a restaurant",
    "knowledge": "knowledge from books", "tomorrow": "see you tomorrow", "address": "a home address",
    "beginning": "the beginning of a film", "library": "borrow books from the library", "neighbor": "a next door neighbor",
    "abundant": "abundant food and water", "reluctant": "reluctant to leave", "fragile": "a fragile glass",
    "ancient": "ancient Egypt", "transparent": "transparent glass", "inevitable": "an inevitable result",
    "diligent": "a diligent student", "obsolete": "obsolete technology", "candid": "a candid photo",
    "vivid": "a vivid dream", "scarce": "scarce water in the desert", "hostile": "a hostile enemy",
    "concise": "a short and concise answer", "gradual": "a slow and gradual change", "bring": "bring a gift",
    "teach": "teach a class", "fly": "fly a plane", "begin": "begin a lesson", "choose": "choose a color",
    "write": "write a letter", "catch": "catch a ball", "drive": "drive a car", "child": "a mother and child",
    "tooth": "brush a tooth", "knife": "a knife and fork", "city": "a big city", "woman": "a man and a woman",
    "leaf": "a leaf on a tree", "good": "a good book", "bad": "a bad day", "big": "a big house",
    "smart": "a smart student", "angry": "an angry man", "quick": "a quick lunch", "afraid": "afraid of the dark",
    "difficult": "a difficult exam", "important": "an important meeting", "expand": "expand a business",
    "victory": "victory in a battle", "arrive": "arrive at the airport", "shallow": "a shallow pool",
    "polite": "a polite child", "borrow": "borrow some money", "increase": "increase the price",
    "permanent": "a permanent job", "brave": "a brave soldier", "full": "a full glass",
    "success": "success in business", "cheap": "a cheap ticket", "maximum": "the maximum speed",
}


def main():
    rows = []
    for line in (HERE / "heldout_v2.jsonl").read_text().splitlines():
        q = json.loads(line)
        for pattern, longer in PATTERNS:
            m = re.fullmatch(pattern, q["prompt"])
            if m:
                word, kind = m.groups()[-1], m.groups()[0]
                rows.append({"id": q["id"], "word": word, "longer": longer.format(w=word, k=kind),
                             "context": f"{q['prompt']} as in {CONTEXT[word]}"})
    (HERE / "heldout_v2_wordings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "questions")


if __name__ == "__main__":
    main()
