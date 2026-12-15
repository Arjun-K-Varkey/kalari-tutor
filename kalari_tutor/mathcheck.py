"""Checks done in code, not by the model: numbers in text, the learner's arithmetic, and how Malayalam a reply is."""

from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction

# Malayalam digits ൦..൯ (U+0D66..U+0D6F) to ASCII, and the maths signs learners actually type
_DIGITS = {0x0D66 + i: str(i) for i in range(10)}
_SIGNS = {"−": "-", "–": "-", "×": "*", "÷": "/", "x": "*", "X": "*"}
NUM = r"-?\d[\d,]*(?:\.\d+)?"


def normalise(text: str) -> str:
    return (text or "").translate(_DIGITS)


def numbers(text: str) -> list[Fraction]:
    """Every number in a text, exact. A comma between digit groups is dropped (10,000 -> 10000)."""
    out = []
    for n in re.findall(NUM, normalise(text)):
        n = n.rstrip(",").replace(",", "")
        try:
            out.append(Fraction(n))
        except ValueError:
            pass
    return out


def states(text: str, value: Fraction) -> bool:
    """True when the text contains the value as a number of its own (85 counts in '85%', 0.85 does not)."""
    return value in numbers(text)


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def arithmetic(expr: str) -> Fraction | None:
    """The value of plain arithmetic (numbers, + - * / and brackets), read with ast and never run as code."""
    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return Fraction(str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = walk(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        raise ValueError("not plain arithmetic")
    expr = normalise(expr)
    for a, b in _SIGNS.items():
        expr = expr.replace(a, b)
    try:
        return walk(ast.parse(expr.replace(",", "").strip(), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def check_steps(text: str) -> list[str]:
    """Every 'expression = number' the learner wrote, checked. Returns the wrong ones with their right value."""
    t = normalise(text)
    for a, b in {"−": "-", "–": "-", "×": "*", "÷": "/"}.items():
        t = t.replace(a, b)
    wrong, parts = [], t.split("=")
    # Each '=' joins the arithmetic just before it to the arithmetic just after it, so chains like
    # '1 - 3 + 6 = 4' and '2*0.5 + 3*(-1) + 6 = 1 - 3 + 6 = 4' are checked link by link.
    for left, right in zip(parts, parts[1:]):
        lm = re.search(r"[\d.\s()+\-*/xX,]+$", left)
        rm = re.match(r"[\d.\s()+\-*/xX,]+", right)
        if not lm or not rm:
            continue
        lhs, rhs = lm.group(0).strip(" .,"), rm.group(0).strip(" .,")
        if not re.search(r"[\d)]\s*[-+*/xX]\s*[\d(]", lhs):      # needs a real operation, not just '(-2)'
            continue
        a, b = arithmetic(lhs), arithmetic(rhs)
        if a is not None and b is not None and a != b:
            wrong.append(f"{lhs} = {rhs} തെറ്റാണ്; ശരി {float(a):g}")
    return wrong


def malayalam_share(text: str) -> float:
    """Share of letters in Malayalam script among Malayalam + Latin letters (digits and signs ignored).
    English technical words in a Malayalam reply are fine; a reply that drifts fully into English scores near 0."""
    ml = sum(1 for c in text or "" if "ഀ" <= c <= "ൿ")
    latin = sum(1 for c in text or "" if c.isascii() and c.isalpha())
    return ml / (ml + latin) if ml + latin else 0.0


_FOREIGN_SCRIPTS = (
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Oriya", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Sinhala", 0x0D80, 0x0DFF),
    ("Arabic", 0x0600, 0x06FF),
    ("CJK", 0x4E00, 0x9FFF),
)


def foreign_script(text: str) -> list[str]:
    """Return names of any non-Malayalam Indic or other non-Latin scripts present in text."""
    found: list[str] = []
    for c in text or "":
        cp = ord(c)
        for name, lo, hi in _FOREIGN_SCRIPTS:
            if lo <= cp <= hi:
                if name not in found:
                    found.append(name)
                break
    return found


def strip_foreign_script(text: str) -> str:
    """Remove whitespace-delimited words containing any foreign-script character."""
    return " ".join(w for w in (text or "").split() if not foreign_script(w)).strip()
