"""Write numbers as words before they reach the voice.

The Piper voice often pauses inside numbers of three or more digits: "250" comes out as "two, one hundred
fifty". In words it reads them correctly. Fractions, times, ordinals, ranges and codes ("3/4", "9:30", "21st",
"10-20", "007") are left as they are, and so is any number too long to say usefully.
"""

from __future__ import annotations

import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")]
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_RE = re.compile(rf"(?<![\w.,:/$€£-])(?P<sign>[-−])?(?P<cur>\$)?(?P<int>{_NUMBER})(?:\.(?P<frac>\d+))?(?P<pct>\s?%)?"
                 r"(?![\w:/$€£-]|[.,]\d)")


def words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")
    for size, name in _SCALES:
        if n >= size:
            return f"{words(n // size)} {name}" + (f" {words(n % size)}" if n % size else "")
    raise AssertionError(n)


def _one(m: re.Match) -> str:
    digits, frac = m["int"].replace(",", ""), m["frac"]
    if (len(digits) > 1 and digits[0] == "0") or len(digits) > 15:
        return m.group()
    n = int(digits)
    out = "minus " if m["sign"] else ""
    if m["cur"]:
        out += f"{words(n)} dollar{'' if n == 1 else 's'}"
        if frac and len(frac) <= 2:
            cents = int(frac.ljust(2, "0"))
            if cents:
                out += f" and {words(cents)} cent{'' if cents == 1 else 's'}"
        elif frac:
            return m.group()
    else:
        out += words(n) + (" point " + " ".join(_ONES[int(d)] for d in frac) if frac else "")
    return out + (" percent" if m["pct"] else "")


def spell_out_numbers(text: str) -> str:
    return _RE.sub(_one, text)
