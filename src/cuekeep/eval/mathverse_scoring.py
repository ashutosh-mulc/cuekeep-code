"""Rule based scoring for MathVerse answers, version 2.

The official MathVerse protocol asks a GPT model to judge each answer. We score by rule so that every
run can be rescored for free and two conditions are always judged the same way.

Version 1 compared most free form answers as text. It failed on gold answers such as "Area =113.1 cm^2",
where a model answering 113.1 was marked wrong. About one in five free form golds on this benchmark
carries a label, a unit or a LaTeX form of that kind. Version 2 removes the label and units, evaluates
LaTeX numbers (fractions, roots, pi) and compares values.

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

SCORER_VERSION = 2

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
    re.compile(r"\b([A-H])\b"),
]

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


def math_value(s: str) -> Optional[float]:
    """The number an answer stands for, for example "3", "-2.5", "3/4", "\\frac{9\\sqrt{3}}{2}" or "121\\pi".
    None when it is not a single number (words, variables, lists, points, a division by zero)."""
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
    tokens = _TOKEN.findall(s)
    if "".join(tokens) != s:
        return None
    expression = []
    for token in tokens:                      # write out implied multiplication, as in 2pi or 3sqrt(2)
        if expression and (expression[-1][-1].isdigit() or expression[-1] in ("pi", ")")) \
                and (token[0].isdigit() or token[0] == "." or token in ("pi", "sqrt", "(")):
            expression.append("*")
        expression.append(token)
    try:
        value = _walk(ast.parse("".join(expression), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None
    return value if math.isfinite(value) else None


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


def _free_form(region: str, gold: str) -> Tuple[Any, bool]:
    """(what was read from the answer, whether it matches the gold)."""
    gold_clean, answer = clean_math(gold).lstrip("= "), clean_math(region)
    if not answer:
        return None, False
    if not gold_clean:
        return answer[-60:], False
    if _states(answer, gold_clean):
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
        return body[-60:], _states(body, gold_body)
    value = math_value(body)
    if value is None:
        value = _trailing_value(body)
    if value is None:
        return body[-60:], False
    return value, abs(value - gold_value) <= _TOLERANCE * max(1.0, abs(gold_value))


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
        for pattern in _LETTER_PATTERNS:
            hits = pattern.findall(region) or pattern.findall(final)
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
        score = score_mathverse(saved["text"], r["gold"], r.get("question_type"))
        forced = None
        if r.get("forced") and "forced_text" in saved:
            forced = score_mathverse(saved["text"] + saved["forced_text"], r["gold"], r.get("question_type"))
            r["forced_correct"] = forced["correct"]
        r.setdefault("correct_at_run", r["correct"])
        r["correct"], r["scorer"] = score["correct"], SCORER_VERSION
        if "ref_answer" in r and r["id"] not in references:
            continue                                  # keep both answers as they were read at run time
        r["extracted_answer"] = score["pred"]
        if forced is not None:
            r["forced_answer"] = forced["pred"]
        if "ref_answer" in r:
            r["ref_answer"] = score_mathverse(references[r["id"]]["text"], r["gold"], r.get("question_type"))["pred"]
    return rows
