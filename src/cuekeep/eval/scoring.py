"""Rule-based answer scoring for the in-repo reference harness (E002).

Thinking models write `… </think> answer`; only the text after the last `</think>` is scored.
These rules are deliberately simple and conservative: an unparseable answer is wrong. Official
leaderboards often use an LLM judge to extract answers, so rule-based accuracy can sit a few points
below them; gate G6 allows 8 points for this and for sampling noise.
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional

_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_LETTER_PATTERNS = [
    re.compile(r"\\boxed\{\s*\(?([A-H])\)?\s*\}"),
    # The keyword is matched in any case, the option letter only in upper case: "the answer is a right angle"
    # must not read as option "a" (which could never equal an upper-case gold letter anyway).
    re.compile(r"(?i:answer|option|choice)\s*(?:(?i:is)|:)?\s*\(?\**\s*([A-H])\b"),
    re.compile(r"\(([A-H])\)"),
    re.compile(r"\b([A-H])\b"),
]


def final_answer_text(text: str) -> str:
    return text.split("</think>")[-1].strip()


def last_boxed(text: str) -> Optional[str]:
    """Content of the last \\boxed{...}, with nested braces."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 0, i + len("\\boxed{")
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            if depth == 0:
                return text[j:k].strip()
            depth -= 1
    return None


def _last_number(s: str) -> Optional[float]:
    nums = _NUM.findall(s)
    return float(nums[-1].replace(",", "")) if nums else None


def score_mathvista(text: str, answer: str, question_type: str, answer_type: str,
                    choices: Optional[List[str]] = None, precision: Optional[float] = None) -> Dict[str, Any]:
    """MathVista testmini: option letter → choice text; integer; float at `precision` decimals; list."""
    final = final_answer_text(text)
    region = last_boxed(final) or final
    pred: Any = None
    if question_type == "multi_choice" and choices:
        for pat in _LETTER_PATTERNS:
            hits = pat.findall(region) or pat.findall(final)
            hits = [h for h in hits if ord(h) - 65 < len(choices)]
            if hits:
                pred = choices[ord(hits[-1]) - 65]
                break
        if pred is None:                                  # no letter: accept an exact choice text
            present = [c for c in choices if c and c in region]
            pred = max(present, key=len) if present else None
        return {"pred": pred, "correct": pred is not None and str(pred).strip() == str(answer).strip()}
    if answer_type == "integer":
        x = _last_number(region)
        pred = None if x is None else round(x)
        return {"pred": pred, "correct": pred is not None and x == round(x) and pred == int(float(answer))}
    if answer_type == "float":
        x = _last_number(region)
        digits = int(precision) if precision is not None else 2
        pred = None if x is None else round(x, digits)
        return {"pred": pred, "correct": pred is not None and pred == round(float(answer), digits)}
    if answer_type == "list":
        m = re.findall(r"\[[^\[\]]*\]", region)
        try:
            pred = ast.literal_eval(m[-1]) if m else None
            gold = ast.literal_eval(answer)
            ok = pred is not None and [float(a) for a in pred] == [float(b) for b in gold]
        except (ValueError, SyntaxError, TypeError):
            ok = False
        return {"pred": pred, "correct": ok}
    return {"pred": region[-50:], "correct": region.strip().lower() == str(answer).strip().lower()}


def score_sample(sample: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Dispatch on the sample's dataset (from its id)."""
    sid = sample["id"]
    meta = sample.get("meta", {})
    if sid.startswith("mathvista-"):
        return score_mathvista(text, sample["answer"], meta.get("question_type"), meta.get("answer_type"),
                               meta.get("choices"), meta.get("precision"))
    if sid.startswith("sspro-"):
        from ..data.screenspot_pro import score_click
        c = score_click(text, sample["bbox"], meta["img_size"])
        return {"pred": c["point"], "correct": bool(c["hit_rel1000"]), "hit_pixels": bool(c["hit_pixels"]),
                "parsed": c["parsed"]}
    raise ValueError(f"no scorer for sample {sid}")


# ----------------------------------------------------------------------------- MathVerse (gate G11)

_TEXT_CMD = re.compile(r"\\(?:text|mathrm|textbf|mbox)\{([^{}]*)\}")
_UNITS = re.compile(r"(?<![A-Za-z])(?:cm|mm|km|m|units?|degrees?|deg|inches|inch|feet|ft|meters?|square)(?:\^?\{?[23]\}?|²|³)?(?![A-Za-z])")


def _norm_math(s: str) -> str:
    s = s.strip().strip(".").replace("$", "")
    s = _TEXT_CMD.sub(r"\1", s)
    for a, b in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""), ("^\\circ", ""),
                 ("^{\\circ}", ""), ("\\circ", ""), ("°", ""), ("\\,", ""), ("\\!", ""), ("\\ ", ""), ("π", "\\pi")):
        s = s.replace(a, b)
    s = _UNITS.sub("", s)
    return re.sub(r"\s+", "", s).lower()


def _math_value(s: str) -> Optional[float]:
    """A number from a normalised answer: 3, -2.5, 3/4, \\frac{a}{b}, k\\sqrt{n}, \\sqrt{n}, kπ. None otherwise,
    including text that only looks numeric (".", "1.2.3") and a zero denominator ("3/0")."""
    try:
        return _math_value_unchecked(s)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _math_value_unchecked(s: str) -> Optional[float]:
    import math

    s = s.replace("{", "(").replace("}", ")")
    m = re.fullmatch(r"\\frac\((-?[\d.]+)\)\((-?[\d.]+)\)", s)
    if m:
        return float(m.group(1)) / float(m.group(2))
    m = re.fullmatch(r"(-?[\d.]*)\\sqrt\(?([\d.]+)\)?", s)
    if m:
        k = m.group(1)
        k = -1.0 if k == "-" else (float(k) if k else 1.0)
        return k * math.sqrt(float(m.group(2)))
    m = re.fullmatch(r"(-?[\d.]*)\\pi", s)
    if m:
        k = m.group(1)
        return (-1.0 if k == "-" else (float(k) if k else 1.0)) * math.pi
    m = re.fullmatch(r"(-?[\d.]+)/([\d.]+)", s)
    if m:
        return float(m.group(1)) / float(m.group(2))
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def score_mathverse(text: str, answer: str, question_type: str) -> Dict[str, Any]:
    """MathVerse by rule (the official protocol uses a GPT judge, so free-form accuracy here is a lower
    bound; the gates compare conditions on the same items, so the scorer's bias is shared).

    Multiple choice: the upper-case option letter after </think> (\\boxed{} first). Free form: numeric equality
    within 1e-2 × max(1, |gold|) after removing units, degrees and LaTeX wrappers (1 % relative for |gold| ≥ 1,
    0.01 absolute below 1), else normalised string equality.
    A trace without </think> (cut by the token cap) has no answer.
    """
    if "</think>" not in text:
        return {"pred": None, "correct": False, "parsed": False}
    final = final_answer_text(text)
    region = last_boxed(final) or final
    gold = str(answer).strip()
    if question_type == "multi-choice":
        pred = None
        for pat in _LETTER_PATTERNS:
            hits = pat.findall(region) or pat.findall(final)
            if hits:
                pred = hits[-1]
                break
        g = re.match(r"\(?([A-H])\b", gold)
        return {"pred": pred, "correct": pred is not None and g is not None and pred == g.group(1), "parsed": pred is not None}
    p_norm, g_norm = _norm_math(region), _norm_math(gold)
    pv, gv = _math_value(p_norm), _math_value(g_norm)
    if pv is None and region:                 # e.g. "the length is 5" → last number
        x = _last_number(region)
        pv = x if x is not None else None
    if pv is not None and gv is not None:
        ok = abs(pv - gv) <= 1e-2 * max(1.0, abs(gv))
    else:
        ok = bool(p_norm) and p_norm == g_norm
    return {"pred": (pv if pv is not None else p_norm[-60:]) if region else None, "correct": ok, "parsed": bool(region)}


def score_item(item: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Scorer for the gate conditions (G11–G21): dispatch on the item's dataset."""
    ds = (item.get("row_extra") or {}).get("dataset")
    if ds == "mathverse":
        return score_mathverse(text, item["answer"], item["meta"].get("question_type"))
    if ds == "chart_pairs":
        from ..data.chart_pairs import score_chart
        return score_chart(text, item["answer"], item["meta"]["kind"], item["meta"]["labels"])
    if ds in ("refcoco", "textvqa", "countbench", "chartqa"):       # E016–E020
        from .wherewhat_scoring import score_wherewhat
        return score_wherewhat(item, text)
    return score_sample(item, text)
