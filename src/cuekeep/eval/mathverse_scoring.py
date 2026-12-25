"""Rule based scoring for MathVerse answers, version 3.

The official MathVerse protocol asks a GPT model to judge each answer. We score by rule so that every
run can be rescored for free and two conditions are always judged the same way.

Version 1 compared most free form answers as text. It failed on gold answers such as "Area =113.1 cm^2",
where a model answering 113.1 was marked wrong. About one in five free form golds on this benchmark
carries a label, a unit or a LaTeX form of that kind. Version 2 removes the label and units, evaluates
LaTeX numbers (fractions, roots, pi) and compares values.

Version 3 fixes errors found by reading answers. A polynomial written in another form now counts. A domain
and a range may be given without their two labels. A capital letter that nothing marks as the choice is
taken as one only where the answer states it, on its last line or heading a line of its own, because
elsewhere it is mostly the article "A", a point of the diagram or one of the listed choices.

A trace that never wrote </think> (cut off by the token cap) has no answer and counts as wrong.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..tracking.records import read_jsonl_gz
from .answer_format import plain_text

SCORER_VERSION = 3

# Accepted error: 1 % of the gold value, or 0.01 when the gold value is smaller than 1.
_TOLERANCE = 1e-2

_WRAPPER = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|mbox|operatorname|boldsymbol)\s*\{([^{}]*)\}")
_DEGREE = r"(?:\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|\\circ|\\degree|°|掳)"
# A compass bearing written "315°T". The T only says "measured from true north".
_TRUE_BEARING = re.compile(r"(" + _DEGREE + r")\s*T(?![A-Za-z])")

_UNIT_NAMES = (r"(?:millimet(?:er|re)s?|centimet(?:er|re)s?|kilomet(?:er|re)s?|met(?:er|re)s?|mm|cm|km|m|"
               r"inches|inch|feet|ft|yards?|miles?|units?|kg|lit(?:er|re)s?)")
# A unit must follow a number, a bracket or pi. It must not be followed by an operator, so that the
# variable m in "2m+1" survives.
_UNITS = re.compile(r"(?:(?<=[\d)}\]])|(?<=\\pi))\s*(?:(?:square|cubic|sq\.?)\s+)?" + _UNIT_NAMES +
                    r"(?![A-Za-z])(?:\s*(?:\^\s*\{?\s*[23]\s*\}?|²|³))?(?!\s*[+\-*/=(])")

# The left side of "label = value": a word or words, a variable, a function such as g(x), a segment or an angle.
_LABEL = re.compile(r"(?:[A-Za-z][A-Za-z .]*:?|[A-Za-z]\s*\(\s*[A-Za-z]\s*\)|\\angle\s*[A-Z0-9]+|\\[A-Za-z]+)")

_LETTER_PATTERNS = [
    re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-H])\)?\s*\}"),
    # The keyword may be in any case but the option letter must be a capital, so that
    # "the answer is a right angle" is not read as option a.
    re.compile(r"(?i:answer|option|choice)\**\s*(?:(?i:is)|[:：])?\s*\**\s*\(?\**\s*([A-H])\b"),
    re.compile(r"\(([A-H])\)"),
]
# A capital letter on its own, the last thing tried when nothing above marks a choice.
_LONE_LETTER = re.compile(r"\b([A-H])\b")
# A line such as "**B. 5.46**", which states a choice wherever it stands. A list bullet does not match.
_LEADS_LINE = re.compile(r"[\s*#>]*([A-H])[.):]")
# A letter right after one of these names a point and not a choice.
_POINT_NAME = re.compile(r"(?i)(?:point|vertex|angle|∠)[\s$*]*$")
# "A" before one of these words is a choice. Before any other word at the start of a sentence it is the article.
_AFTER_CHOICE_A = {"and", "appears", "as", "because", "fits", "gives", "is", "matches", "or", "seems", "since",
                   "was", "would"}

# "Final answer: ..." or "Final value: ..." at the start of the closing statement.
_ANSWER_MARK = re.compile(r"(?i)(?:answer|value)\**\s*(?:is)?\s*[:：]\**")


def _last_boxed(text: str) -> Optional[str]:
    """The content of the last \\boxed{...}, keeping nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    body = start + len("\\boxed{")
    depth = 0
    for k in range(body, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            if depth == 0:
                return text[body:k].strip()
            depth -= 1
    return None


def _is_article(before: str, after: str) -> bool:
    """True when a capital A is the English article, as in "A transversal cuts both lines"."""
    opens = not before.strip(" \t*#>-•|") or before.rstrip(" \t*").endswith((".", "!", "?"))
    word = re.match(r"[ \t]+([a-z]+)", after)
    return opens and bool(word) and word.group(1) not in _AFTER_CHOICE_A


def _lone_letters(text: str) -> List[str]:
    """The capital letters of an answer that can stand for the chosen option when nothing marks one.

    A letter counts only on the last line that says anything, on a line of its own, or at the head of a line
    as in "B. 5.46". Letters elsewhere are mostly points of the diagram or the choices being listed, above
    all in a trace that was cut off. The article "A" and a name such as "point B" never count."""
    lines = [line for line in text.splitlines() if re.search(r"[A-Za-z0-9]", line)]
    heads = [bool(_LEADS_LINE.match(line)) for line in lines]
    letters = []
    for k, line in enumerate(lines):
        listed = (k > 0 and heads[k - 1]) or (k + 1 < len(lines) and heads[k + 1])
        states = re.fullmatch(r"\W*[A-H]\W*", line) or (heads[k] and not listed)
        if k != len(lines) - 1 and not states:
            continue
        for hit in _LONE_LETTER.finditer(line):
            before, after = line[:hit.start()], line[hit.end():]
            if _POINT_NAME.search(before) or (hit.group(1) == "A" and _is_article(before, after)):
                continue
            letters.append(hit.group(1))
    return letters


def clean_math(s: str) -> str:
    """Remove everything that only affects how an answer looks: math delimiters, markdown emphasis,
    LaTeX text wrappers, spacing commands, degree signs and units."""
    for mark in ("$", "\\(", "\\)", "\\[", "\\]", "**", "__", "`"):
        s = s.replace(mark, " ")
    previous = None
    while previous != s:                      # wrappers can be nested
        previous, s = s, _WRAPPER.sub(r" \1 ", s)
    for old, new in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""),
                     ("\\qquad", " "), ("\\quad", " "), ("\\,", ""), ("\\!", ""), ("\\;", " "), ("\\:", " "),
                     ("\\ ", " "), ("~", " "), ("π", "\\pi "), ("−", "-"), ("≈", "\\approx ")):
        s = s.replace(old, new)
    s = _TRUE_BEARING.sub(r"\1", s)
    s = re.sub(_DEGREE, "", s)
    s = re.sub(r"(?<=\d)\s*degrees?\b", "", s)
    s = _UNITS.sub("", s)
    return s.strip().rstrip(".").strip()


def _squash(s: str) -> str:
    """Text form used when two answers cannot be compared as numbers."""
    return re.sub(r"\s+", "", s).lower()


_SAFE_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
                ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}
_TOKEN = re.compile(r"\d+\.\d+|\.\d+|\d+|pi|sqrt|\*\*|[-+*/()]")
_TOKEN_WITH_LETTERS = re.compile(_TOKEN.pattern + r"|[a-z]")
# A polynomial multiplied out: {((variable, power), ...): coefficient}.
_Poly = Dict[Tuple[Tuple[str, int], ...], float]


def _walk(node: ast.AST) -> float:
    """Evaluate a parsed arithmetic expression. Anything that is not plain arithmetic raises."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _walk(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left, right = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 20 or (left < 0 and right != int(right))):
            raise ValueError("power out of range")
        return _SAFE_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sqrt" and len(node.args) == 1:
        return math.sqrt(_walk(node.args[0]))
    raise ValueError("not an arithmetic expression")


def _arithmetic(s: str, letters: bool = False) -> Optional[str]:
    """An answer rewritten as a Python arithmetic expression, or None when something in it is not
    arithmetic. With letters, each single lower case letter is a variable."""
    s = s.strip().rstrip(".")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)             # thousands separator
    if not s or re.search(r"\d\s+\d", s) or re.search(r"\d\s*\\frac", s):
        return None                                            # two numbers, or a mixed number such as 3 1/2
    s = s.replace("√", "\\sqrt ")
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s)
    previous = None
    while previous != s:                      # replace the innermost braces first
        previous = s
        s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\s*\[\s*(\d+)\s*\]\s*\{([^{}]*)\}", r"((\2)**(1/\1))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
        s = re.sub(r"\^\s*\{([^{}]*)\}", r"**(\1)", s)
    for old, new in (("\\pi", " pi "), ("\\cdot", "*"), ("\\times", "*"), ("^", "**"), ("{", "("), ("}", ")")):
        s = s.replace(old, new)
    s = re.sub(r"\s+", "", s)
    tokens = (_TOKEN_WITH_LETTERS if letters else _TOKEN).findall(s)
    if "".join(tokens) != s:
        return None
    expression: List[str] = []
    for token in tokens:                      # write out implied multiplication, as in 2pi or 3sqrt(2)
        if expression:
            last = expression[-1]
            variable = len(last) == 1 and last.isalpha()
            number = token[0].isdigit() or token[0] == "."
            if variable and number:
                return None                    # x2 may be a subscript
            if (last[-1].isdigit() or last in ("pi", ")") or variable) \
                    and (number or token[0].isalpha() or token == "("):
                expression.append("*")
        expression.append(token)
    return "".join(expression)


def math_value(s: str) -> Optional[float]:
    """The number an answer stands for, for example "3", "-2.5", "3/4", "\\frac{9\\sqrt{3}}{2}" or "121\\pi".
    None when it is not a single number (words, variables, lists, points, a division by zero)."""
    expression = _arithmetic(s)
    if expression is None:
        return None
    try:
        value = _walk(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None
    return value if math.isfinite(value) else None


def _product(a: _Poly, b: _Poly) -> _Poly:
    """Two multiplied out polynomials, multiplied. Raises ValueError when that would take very long."""
    if len(a) * len(b) > 10_000:
        raise ValueError("too many terms")
    out: _Poly = {}
    for powers_a, x in a.items():
        for powers_b, y in b.items():
            powers = dict(powers_a)
            for name, power in powers_b:
                powers[name] = powers.get(name, 0) + power
            key = tuple(sorted(powers.items()))
            out[key] = out.get(key, 0.0) + x * y
    return out


def _expand(node: ast.AST) -> _Poly:
    """A parsed expression multiplied out. Anything that is not a polynomial raises ValueError."""
    if isinstance(node, ast.Name) and len(node.id) == 1:
        return {((node.id, 1),): 1.0}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
        return {key: sign * value for key, value in _expand(node.operand).items()}
    if not isinstance(node, ast.BinOp):
        return {(): _walk(node)}              # a number, pi or a square root of numbers
    left, right = _expand(node.left), _expand(node.right)
    if isinstance(node.op, (ast.Add, ast.Sub)):
        sign = -1.0 if isinstance(node.op, ast.Sub) else 1.0
        for key, value in right.items():
            left[key] = left.get(key, 0.0) + sign * value
        return left
    if isinstance(node.op, ast.Mult):
        return _product(left, right)
    constant = right.get((), 0.0) if set(right) <= {()} else None
    if isinstance(node.op, ast.Div) and constant:
        return {key: value / constant for key, value in left.items()}
    if isinstance(node.op, ast.Pow) and constant is not None:
        if set(left) <= {()}:
            return {(): _walk(node)}
        if constant == int(constant) and 0 <= constant <= 8:
            out: _Poly = {(): 1.0}
            for _ in range(int(constant)):
                out = _product(out, left)
            return out
    raise ValueError("not a polynomial")


def _polynomial(s: str) -> Optional[_Poly]:
    """The expression an answer stands for, multiplied out, without terms that cancelled. None when it
    holds words or is not a polynomial."""
    if re.search(r"[a-z]{3}", re.sub(r"\\[a-z]+|sqrt|pi", " ", s)):      # a word such as "odd" or "sin"
        return None
    expression = _arithmetic(s, letters=True)
    if expression is None:
        return None
    try:
        terms = _expand(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None
    return {key: value for key, value in terms.items() if abs(value) > 1e-12}


def _same_polynomial(answer: str, gold: str) -> bool:
    """True when both are one polynomial in the same variables, as -(x+1)^2+2 and -x^2-2x+1 are."""
    # "no" and "on" are words and not products, so the gold must look like arithmetic.
    if not re.search(r"[-+*^/]|\\(?:frac|sqrt|pi|cdot|times)|\d\s*[a-z(]", gold):
        return False
    a, b = _polynomial(answer), _polynomial(gold)
    if a is None or b is None:
        return False
    names = {name for key in b for name, _ in key}
    if not names or names != {name for key in a for name, _ in key}:
        return False
    # Coefficients are sums of a few floats, so equal ones agree far more closely than this.
    return all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <= 1e-9 * max(1.0, abs(b.get(k, 0.0))) for k in set(a) | set(b))


def split_label(s: str) -> Tuple[Optional[str], str]:
    """("Area", "113.1") for "Area = 113.1". (None, s) when s is not of the form label = value."""
    parts = [p.strip() for p in s.split("=")]
    if len(parts) != 2:
        return None, s
    left, right = parts
    if _LABEL.fullmatch(left):
        return left.rstrip(":").strip(), right
    if len(right) == 1 and right.isalpha() and math_value(left) is not None:      # written "5 = s"
        return right, left
    return None, s


def declared_answer(final: str) -> str:
    """The part of the text after </think> that states the answer: the last \\boxed{...}, else what follows
    the last "Final answer:", else the last line that has any content."""
    boxed = _last_boxed(final)
    if boxed:
        return boxed
    marks = list(_ANSWER_MARK.finditer(final))
    if marks:
        # Drop the emphasis and display math marks that open the answer, but keep a leading \frac.
        rest = re.sub(r"^(?:\s|\*|\$|\\\[)+", "", final[marks[-1].end():])
        rest = re.split(r"\n\s*\n", rest)[0]
        if clean_math(rest):
            return rest
    lines = [line for line in final.splitlines() if clean_math(line).strip("-#* ")]
    return lines[-1] if lines else final


def _trailing_value(s: str) -> Optional[float]:
    """The value at the end of a sentence such as "so the length is 2\\sqrt{3}". Falls back to the last
    number in the sentence."""
    tail = re.search(r"(?:\\frac|\\sqrt|\\pi|\\cdot|\\times|√|[\d.\s+\-*/^{}()\[\]])+$", s)
    if tail:
        value = math_value(tail.group(0).strip(" .+*/^"))
        if value is not None:
            return value
    without_exponents = re.sub(r"\^\s*\{?\s*\d+\s*\}?", "", s)
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", without_exponents)
    return float(numbers[-1].replace(",", "")) if numbers else None


def _states(answer: str, gold: str) -> bool:
    """True when the answer is the gold text, or is a sentence that ends in it, such as "the point is (0,0)"."""
    if _squash(answer) == _squash(gold):
        return True
    head = answer[:-len(gold)] if answer.endswith(gold) else ""
    return bool(re.search(r"(?:\bis|\bare|:)\s*$", head))


_DOMAIN_RANGE = re.compile(r"(?i)^domain\s*:?\s*(.+?)\s*(?:[,;]|\band\b)\s*range\s*:?\s*(.+)$")
_INTERVAL = re.compile(r"[(\[][^()\[\]]*,[^()\[\]]*[)\]]")


def _domain_and_range(answer: str, gold: str) -> bool:
    """True when the gold gives a domain and a range and the answer is those two intervals in that order,
    with or without the two labels."""
    wanted = _DOMAIN_RANGE.match(gold)
    if not wanted:
        return False
    if re.sub(r"(?i)domain|range|\band\b|[\s,;:]", "", _INTERVAL.sub(" ", answer)):
        return False                                      # something besides the two intervals
    found = [_squash(interval) for interval in _INTERVAL.findall(answer)]
    if [word.lower() for word in re.findall(r"(?i)domain|range", answer)][:1] == ["range"]:
        found.reverse()
    return found == [_squash(wanted.group(1)), _squash(wanted.group(2))]


def _free_form(region: str, gold: str) -> Tuple[Any, bool]:
    """(what was read from the answer, whether it matches the gold)."""
    gold_clean, answer = clean_math(gold).lstrip("= "), clean_math(region)
    if not answer:
        return None, False
    if not gold_clean:
        return answer[-60:], False
    if _states(answer, gold_clean) or _domain_and_range(answer, gold_clean):
        return answer[-60:], True

    gold_label, gold_body = split_label(gold_clean)
    if gold_label is None and "=" in gold_clean:
        # The gold answer is an equation such as x^2+y^2=16, and only that same equation counts.
        return answer[-60:], False

    # The gold answer is a value. In a chain such as "A = pi r^2 = 9 pi" the value is the last part.
    parts = [p.strip() for p in re.split(r"=|\\approx", answer)]
    body = parts[-1]
    if gold_label and len(parts) > 1:
        label = parts[-2].split()[-1] if parts[-2] else ""
        if len(gold_label) == 1 and len(label) == 1 and label.isalpha() and label != gold_label:
            return answer[-60:], False                  # y = 0 does not answer x = 0

    gold_value = math_value(gold_body)
    if gold_value is None:                              # a word, an expression, a point or an interval
        return body[-60:], _states(body, gold_body) or _same_polynomial(body, gold_body)
    value = math_value(body)
    if value is None:
        value = _trailing_value(body)
    if value is None:
        return body[-60:], False
    return value, abs(value - gold_value) <= _TOLERANCE * max(1.0, abs(gold_value))


def whole_answer(text: str, answer_whole: bool) -> str:
    """The output of a model without a thinking phase (answer_whole), in the form the scorer reads. The scorer takes the
    text after </think> and gives an output without that tag no answer, so the tag is put in front."""
    return "</think>" + text if answer_whole and "</think>" not in text else text


def score_mathverse(text: str, answer: str, question_type: str) -> Dict[str, Any]:
    """Score one full model output against the gold answer.

    Multiple choice reads the option letter after </think>, preferring \\boxed{}. Free form compares values
    where both sides are numbers and text otherwise. `parsed` is False when the output holds no answer."""
    if "</think>" not in text:
        return {"pred": None, "correct": False, "parsed": False, "scorer": SCORER_VERSION}
    final = text.split("</think>")[-1].strip()
    gold = str(answer).strip()
    lines = {line.strip() for line in gold.splitlines() if line.strip()}
    if len(lines) == 1:                                   # a few golds repeat the same line twice
        gold = lines.pop()
    letter = re.match(r"\(?([A-H])\b", gold)
    if question_type == "multi-choice" and letter:
        region = _last_boxed(final) or final
        pred = None
        for find in [pattern.findall for pattern in _LETTER_PATTERNS] + [_lone_letters]:
            hits = find(region) or find(final)
            if hits:
                pred = hits[-1]
                break
        return {"pred": pred, "correct": pred == letter.group(1), "parsed": pred is not None,
                "scorer": SCORER_VERSION}
    # Free form, and the few multiple choice rows whose gold is a value instead of a letter.
    region = declared_answer(final) if final else ""
    pred, correct = _free_form(region, gold)
    return {"pred": pred, "correct": correct, "parsed": bool(region), "scorer": SCORER_VERSION}


# ----------------------------------------------------------------------------- rescoring saved runs

def _outputs(run_dir: Path) -> Dict[str, Dict[str, Any]]:
    """The saved model outputs of a run by item id. Empty when the run folder has none, as in a decoded
    server report that left them out."""
    path = run_dir / "outputs.jsonl.gz"
    return {o["id"]: o for o in read_jsonl_gz(path)[0]} if path.exists() else {}


def _reference_outputs(run_dir: Path, arm: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """The outputs of the run whose answers this run stored as ref_answer (E013, E021, E022)."""
    config_file = run_dir / "run_config.json"
    if not config_file.exists():
        return {}
    config = json.loads(config_file.read_text()).get("config") or {}
    source = (config.get("source_runs") or {}).get(arm) or config.get("ref_run")
    if not source:
        return {}
    parts = Path(source).parts
    if parts and parts[0] == "runs":                  # relative to the runs folder that holds this run
        return _outputs(run_dir.resolve().parent.parent.joinpath(*parts[1:]))
    return _outputs(Path(source))


def rescore_rows(run_dir: Path, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Judge MathVerse rows again with the current scorer, so that runs made before and after a scorer
    change are judged the same way. The verdict given at run time is kept as correct_at_run.

    Analyses compare extracted_answer with ref_answer, so the two are re-read together or not at all.
    Rows of other datasets, and runs without saved outputs, are returned unchanged."""
    run_dir = Path(run_dir)
    if not any(r.get("dataset") == "mathverse" for r in rows):
        return rows
    outputs = _outputs(run_dir)
    if not outputs:
        return rows
    arm = next((r.get("arm") for r in rows if r.get("arm")), None)
    references = _reference_outputs(run_dir, arm) if any("ref_answer" in r for r in rows) else {}
    for r in rows:
        if r.get("dataset") != "mathverse" or r.get("id") not in outputs:
            continue
        saved = outputs[r["id"]]
        fmt = r.get("answer_format")
        text = whole_answer(plain_text(saved["text"], fmt), bool(r.get("answer_whole")))
        score = score_mathverse(text, r["gold"], r.get("question_type"))
        forced = None
        if r.get("forced") and "forced_text" in saved:
            forced = score_mathverse(plain_text(saved["text"] + saved["forced_text"], fmt), r["gold"],
                                     r.get("question_type"))
            r["forced_correct"] = forced["correct"]
        r.setdefault("correct_at_run", r["correct"])
        r["correct"], r["scorer"] = score["correct"], SCORER_VERSION
        if "ref_answer" in r and r["id"] not in references:
            continue                                  # keep both answers as they were read at run time
        r["extracted_answer"] = score["pred"]
        if forced is not None:
            r["forced_answer"] = forced["pred"]
        if "ref_answer" in r:
            r["ref_answer"] = score_mathverse(plain_text(references[r["id"]]["text"], fmt), r["gold"],
                                              r.get("question_type"))["pred"]
    return rows
