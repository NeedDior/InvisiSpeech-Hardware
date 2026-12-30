"""Exact math for the assistant.

Two parts:

* ``evaluate(expr)``: a safe calculator. It parses the expression with Python's
  ``ast`` module and allows only numbers, + - * / // % **, parentheses and a short list of
  math functions. Nothing is ever passed to ``eval``. +, -, * and / are done with exact
  fractions, so 0.1 + 0.2 is 0.3 and 1/3*3 is 1.
* ``solve_spoken(text)``: answers plain spoken arithmetic directly, with no LLM at all:
  "what is seventeen times twenty three", "what's 15% of 80", "square root of 144".
  It returns None for anything it does not fully understand, and the LLM handles that.

Small local models get multi-digit arithmetic wrong often. A direct answer is exact,
instant and stays on the laptop; for word problems the LLM is asked to write a
``CALC:`` line instead of doing the arithmetic itself (see pipeline.py).
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction


class MathError(ValueError):
    pass


_FUNCS = {
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x), "abs": abs,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
    "atan": math.atan, "log": math.log, "log10": math.log10, "log2": math.log2, "ln": math.log,
    "exp": math.exp, "floor": math.floor, "ceil": math.ceil, "round": round,
    "factorial": None,  # handled separately (exact, bounded)
    "radians": math.radians, "degrees": math.degrees,
}
_CONSTS = {"pi": Fraction(math.pi), "e": Fraction(math.e), "tau": Fraction(math.tau)}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
MAX_EXPONENT = 1000
MAX_FACTORIAL = 170
MAX_LEN = 300


def _num(v):
    return float(v) if isinstance(v, Fraction) else v


def _ev(node):
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value)) if isinstance(node.value, float) else Fraction(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _ev(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(_num(b)) > MAX_EXPONENT:
                raise MathError("exponent too large")
            if isinstance(a, Fraction) and isinstance(b, Fraction) and b.denominator == 1:
                if a == 0 and b < 0:
                    raise MathError("division by zero")
                return a ** int(b)
            r = float(a) ** float(b)
            if isinstance(r, complex):
                raise MathError("no real result")
            return r
        op = _BIN.get(type(node.op))
        if op is None:
            raise MathError("operator not allowed")
        if b == 0 and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            raise MathError("division by zero")
        if isinstance(a, Fraction) and isinstance(b, Fraction):
            return op(a, b)
        return op(float(a), float(b))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS \
            and not node.keywords:
        args = [_ev(x) for x in node.args]
        name = node.func.id
        if name == "factorial":
            if len(args) != 1 or _num(args[0]) != int(_num(args[0])) or not 0 <= _num(args[0]) <= MAX_FACTORIAL:
                raise MathError("factorial needs a whole number from 0 to 170")
            return Fraction(math.factorial(int(_num(args[0]))))
        try:
            r = _FUNCS[name](*[_num(x) for x in args])
        except (ValueError, TypeError, OverflowError) as e:
            raise MathError(f"{name}: {e}") from e
        return Fraction(r) if isinstance(r, int) else r
    raise MathError(f"not allowed in a calculation: {type(node).__name__}")


def evaluate(expr: str):
    """Exact where possible. Returns a Fraction or a float."""
    e = (expr or "").strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", e)
    e = re.sub(r"(\d+(?:\.\d+)?|\))\s*!", r"factorial(\1)", e)
    if not e or len(e) > MAX_LEN:
        raise MathError("empty or too long")
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError as ex:
        raise MathError(f"cannot parse {expr!r}") from ex
    try:
        r = _ev(tree)
    except (OverflowError, ZeroDivisionError) as ex:
        raise MathError(str(ex)) from ex
    if isinstance(r, float) and (math.isnan(r) or math.isinf(r)):
        raise MathError("no finite result")
    return r


def format_number(v, sig: int = 6) -> str:
    """Short, speakable: 391, 0.333333, 2.5, -4, 1.23457e+20 -> '1.23457 times 10 to the 20'."""
    if isinstance(v, Fraction) and v.denominator == 1:
        n = int(v)
        if abs(n) < 10**15:
            return str(n)
        v = float(v)
    x = float(v)
    if x == 0:
        return "0"
    if 1e-4 <= abs(x) < 1e15:
        s = f"{x:.{sig}g}"
        if "e" not in s:
            return s
        x_int = round(x)
        if abs(x - x_int) < 1e-9 * max(1, abs(x)):
            return str(x_int)
    m, ex = f"{x:.{sig - 1}e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"{m} times 10 to the {int(ex)}"


# ------------------------------------------------------------------ spoken arithmetic

_SMALL = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_SMALL.update({"oh": 0, "a": 1, "an": 1})
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
_NUMWORDS = set(_SMALL) | set(_TENS) | set(_SCALES) | {"point"}

_PREFIX = re.compile(r"^(?:hey |ok |okay |so |um |uh |please |)(?:what is|what's|whats|what are|how much is|how much are|"
                     r"calculate|compute|work out|tell me|solve|what do you get for|do you know what)\s+", re.I)
_PHRASES = [  # longest first; applied on the lower-cased, number-converted text
    (r"\b(?:a |one )?quarter of\b", " 1/4 * "), (r"\b(?:a |one )?half of\b", " 1/2 * "),
    (r"\b(?:a |one |1 )?third of\b", " 1/3 * "),
    (r"\bmultiplied by\b", " * "), (r"\btimes\b", " * "), (r"(?<=\d) time (?=\d)", " * "), (r"(?<=\d)\s*x\s*(?=\d)", " * "), (r"\bmultiply\b", " * "),
    (r"\bdivided by\b", " / "), (r"\bdivide by\b", " / "), (r"\bover\b", " / "),
    (r"\bplus\b", " + "), (r"\badded to\b", " + "),
    (r"\bminus\b", " - "), (r"\btake away\b", " - "), (r"\bless\b", " - "),
    (r"\bto the power of\b", " ** "), (r"\braised to the power of\b", " ** "), (r"\braised to\b", " ** "),
    (r"\bto the\b", " ** "),
    (r"\bsquared\b", " ** 2 "), (r"\bcubed\b", " ** 3 "),
    (r"\bmod(?:ulo)?\b", " % "),
    (r"\bpercent of\b", " /100 * "), (r"%\s*of\b", " /100 * "), (r"\bpercent\b", " /100 "),
    (r"\bfactorial\b", " ! "),
]


def _words_to_number(ws: list[str]) -> str | None:
    """['three','hundred','twenty','five'] -> '325'; ['two','point','five'] -> '2.5'."""
    if "point" in ws:
        i = ws.index("point")
        whole = _words_to_number(ws[:i]) if i else "0"
        frac = [str(_SMALL[w]) for w in ws[i + 1:] if w in _SMALL and _SMALL[w] < 10]
        if whole is None or not frac or len(frac) != len(ws) - i - 1:
            return None
        return f"{whole}.{''.join(frac)}"
    # `room` is what the next small word must stay under: "twenty five" is 25, but "twelve fifteen"
    # and "one two three" are not one number, so they give None instead of a sum.
    total, cur, room, last_scale = 0, 0, 100, 10**12
    for w in ws:
        if w in _SMALL or w in _TENS:
            v = _SMALL.get(w, _TENS.get(w))
            if v >= room or (v == 0 and len(ws) > 1):
                return None
            cur += v
            room = 10 if w in _TENS else 0
        elif w == "hundred":
            if cur >= 100:
                return None
            cur = (cur or 1) * 100
            room = 100
        elif w in _SCALES:
            if _SCALES[w] >= last_scale:
                return None
            last_scale = _SCALES[w]
            total += (cur or 1) * last_scale
            cur, room = 0, 100
        else:
            return None
    return str(total + cur)


def words_to_digits(text: str) -> str:
    out, run = [], []

    def flush():
        if run:
            # "a" / "an" alone are articles, not numbers
            if run in (["a"], ["an"]):
                out.extend(run)
            else:
                n = _words_to_number(run)
                out.extend([n] if n is not None else run)
            run.clear()
    toks = re.findall(r"[a-z]+|[^a-z\s]+", text.lower().replace("-", " "))
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if tok in _NUMWORDS:
            run.append(tok)
        elif tok == "and" and run and run[-1] in _SCALES and nxt in _NUMWORDS and nxt not in ("a", "an"):
            continue  # "one hundred and twenty five" is one number
        else:
            flush()
            out.append(tok)
    flush()
    return " ".join(out)


def numbers_in(text: str) -> list[float]:
    """Every number in a reply, in digits or words; "17 dollars and 20 cents" counts as 17.2 as well."""
    t = words_to_digits(text or "")
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"(?<=\d) \. (?=\d)", ".", t)
    out = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t)]
    for d, c in re.findall(r"(\d+) (?:dollars?|euros?|pounds?) (?:and )?(\d{1,2}) (?:cents?|pence)", t):
        out.append(int(d) + int(c) / 100)
    return out


def contradicts(reply: str, results: list[str]) -> bool:
    """True if the reply names numbers but none is near any calculator result.

    Near means within 1 or 1 percent, so rounding ("about 38", "3 buses" for 2.84) passes.
    A reply without numbers cannot be checked and passes too. So does any reply after a failed
    calculation: the model may have worked out the rest itself, and it is often right.
    """
    if any(v.startswith("error") for v in results):
        return False
    want = [float(v) for v in results if re.fullmatch(r"-?\d+(?:\.\d+)?", v)]
    got = numbers_in(reply)
    return bool(want and got) and not any(abs(g - w) <= max(1.0, abs(w) / 100) for g in got for w in want)


@dataclass
class SpokenMath:
    expression: str     # what was evaluated, e.g. "17 * 23"
    value: object
    answer: str         # what to say, e.g. "17 times 23 is 391."


_SAY_OPS = [(" ** 2", " squared"), (" ** 3", " cubed"), (" ** ", " to the power of "), (" * ", " times "),
            (" / ", " divided by "), (" + ", " plus "), (" - ", " minus "), (" % ", " mod ")]


def solve_spoken(text: str) -> SpokenMath | None:
    t = (text or "").strip().rstrip("?.!").strip()
    t = _PREFIX.sub("", t)
    t = re.sub(r"^(?:the )?", "", t, flags=re.I)
    t = words_to_digits(t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    if not re.search(r"\d", t):
        return None
    t = re.sub(r"\b(?:the )?square root of\b", " sqrt ", t)
    t = re.sub(r"\b(?:the )?cube root of\b", " cbrt ", t)
    for rx, rep in _PHRASES:
        t = re.sub(rx, rep, t)
    if re.search(r"[-+]\s*\d+(?:\.\d+)?\s*(?:%|/100)(?!\s*\*)", t):
        return None  # "100 plus 10 percent" means 110 to most people, not 100.1: let the LLM work it out
    t = t.replace("×", " * ").replace("÷", " / ").replace("^", " ** ")
    t = re.sub(r"\b(sqrt|cbrt)\s+(\d+(?:\.\d+)?)", r"\1(\2)", t)
    t = re.sub(r"\s+", " ", t).strip(" =")
    t = re.sub(r"\s*(?:equals?|is)$", "", t)
    if re.search(r"[a-z]", t.replace("sqrt", "").replace("cbrt", "")):
        return None  # words left over: not plain arithmetic, let the LLM handle it
    if not re.search(r"[-+*/%!]|sqrt|cbrt", t):
        return None  # a bare number is not a question
    try:
        v = evaluate(t)
    except MathError:
        return None
    said = f" {t} "
    said = re.sub(r"sqrt\(([^)]*)\)", r"the square root of \1", said)
    said = re.sub(r"cbrt\(([^)]*)\)", r"the cube root of \1", said)
    said = re.sub(r"(\S+) /100 \* (\S+)", r"\1 percent of \2", said)
    said = re.sub(r"(\S+) /100", r"\1 percent", said)
    said = said.replace(" ! ", " factorial ")
    said = said.replace(" 1/4 * ", " a quarter of ").replace(" 1/2 * ", " half of ").replace(" 1/3 * ", " a third of ")
    for a, b in _SAY_OPS:
        said = said.replace(a, b)
    said = re.sub(r"\s+", " ", said).strip()
    shown = format_number(v)
    try:
        approx = Fraction(shown) != Fraction(v)
    except ValueError:
        approx = True  # "x times 10 to the n"
    verb = "is about" if approx else "is"
    ans = f"{said} {verb} {shown}."
    return SpokenMath(t, v, ans[0].upper() + ans[1:])


# ------------------------------------------------------------------ calculator protocol for the LLM

CALC_RE = re.compile(r"^\s*CALC:\s*(.+?)\s*$", re.M)


def _resolve(expr: str, results: list[str]) -> str:
    """Small models write 'x = 15 / 3', '20 - RESULT' or '30 - (RESULT 1 + RESULT 2)'; turn those into plain math."""
    e = re.sub(r"^\s*[A-Za-z_]\w*\s*=(?!=)", "", expr).replace("CALC:", "")

    def value(m: re.Match) -> str:
        i = int(m.group(1)) - 1 if m.group(1) else len(results) - 1
        ok = 0 <= i < len(results) and re.fullmatch(r"-?\d+(?:\.\d+)?", results[i])
        return f"({results[i]})" if ok else m.group()   # unknown: evaluate() reports the error
    return re.sub(r"\bRESULT(?:[ _]?(\d+))?\b", value, e).strip()


def run_calcs(reply: str, earlier: list[str] = ()) -> list[tuple[str, str]]:
    """Evaluate every 'CALC: expr' line in an LLM reply -> [(expr, result or error)].

    `earlier` holds the results of this turn's previous rounds, so that a line can refer to them:
    RESULT is the latest one, RESULT 1 the first.
    """
    out = []
    for expr in CALC_RE.findall(reply or "")[:6]:
        try:
            known = [*earlier, *(v for _, v in out)]
            out.append((expr, format_number(evaluate(_resolve(expr, known)), sig=10)))
        except MathError as e:
            out.append((expr, f"error: {e}"))
    return out
