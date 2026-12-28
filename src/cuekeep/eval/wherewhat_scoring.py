r"""Scorers for the "where vs what" experiments (E016 to E020).

Each scorer returns score (the item's metric, 0 to 1), correct, pred (what was read from the answer), parsed
and scorer (SCORER_VERSION, stored in every row so older rows can be found and scored again).

The answer is the text after </think>. A thinking trace that never closed scores 0. A model without a
thinking phase (Instruct, marked answer_whole) is read from its whole output. short_answer takes the last
\boxed{...}, else what follows "answer is" or "answer:", else the last line.

refcoco     correct when the box overlaps the gold box by at least half (IoU >= 0.5). The box is the first
            "bbox_2d": [x1, y1, x2, y2], else the first list of four numbers, else two points. Qwen3-VL
            writes coordinates on a 0 to 1000 scale (checked against its grounding cookbook, 2026-12-17).
            box_out_of_range marks a box with a coordinate above 1000, which means pixels were written.
textvqa     the official VQA accuracy: each of 10 reference answers is left out in turn and the answer
            scores min(1, matches among the other 9 / 3), after the official text normalisation (the
            contraction table holds the common entries only). correct means at least three references agree.
countbench  the exact count, as digits or a number word up to twenty.
chartqa     pix2struct's relaxed accuracy: a number within 5 % of the reference, else the same text ignoring
            case. If that fails and the reference is a number, the only number in the answer is tried, so
            units, currency signs and a % sign do not matter. A final full stop is ignored in text answers.
            "official" holds pix2struct's own result, without these additions.
            A ChartQA row also holds "vlmeval_correct", VLMEvalKit's relaxed accuracy on the whole answer with no
            extraction of a short answer. E029 compares with a paper that was scored this way. GLM rows are the
            one exception: there the content of GLM's answer box is matched, when it gives one.

Version 2 (2026-12-22) fixed two ChartQA mistakes: "56.6%" did not match 56.6, and "U.S." did not match
itself. The Thinking model writes % more often than Instruct, so the error was uneven across models. It also
changed TextVQA's correct from four references to three. Analyses score version 1 rows again from their
outputs, so every condition of a gate is read by one scorer."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from .answer_format import plain_text
from .scoring import last_boxed

SCORER_VERSION = 2

# ----------------------------------------------------------------------------- the answer text

_EMPH = re.compile(r"(\*\*|__|`)")
_ANS = re.compile(r"(?:final answer|the answer|answer)\s*(?:is\s*:?|:)\s*(.+)", re.IGNORECASE)


def answer_text(text: str, whole: bool = False) -> str | None:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip() if whole else None


def short_answer(ans: str) -> str:
    """The short answer in a reply: the last boxed value, else the text after the last phrase such as "answer is",
    else the last line."""
    b = last_boxed(ans)
    if b is not None:
        out = b
    else:
        m = None
        for m in _ANS.finditer(ans):
            pass
        if m is not None:
            out = m.group(1).split("\n")[0]
        else:
            lines = [ln.strip() for ln in ans.strip().splitlines() if ln.strip()]
            out = lines[-1] if lines else ""
    out = _EMPH.sub("", out).strip()
    out = re.sub(r"^\\text\{(.*)\}$", r"\1", out).strip()
    return out[:-1].strip() if out.endswith(".") else out


# ----------------------------------------------------------------------------- boxes (RefCOCO)

_NUM = r"-?\d+(?:\.\d+)?"
_BBOX2D = re.compile(
    r'"?bbox_2d"?\s*:\s*\[\s*(' + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\]"
)
_LIST4 = re.compile(r"\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\]")
_PAIRS = re.compile(
    r"\(\s*("
    + _NUM
    + r")\s*,\s*("
    + _NUM
    + r")\s*\)\s*[,;]?\s*(?:to|and|-)?\s*\(\s*("
    + _NUM
    + r")\s*,\s*("
    + _NUM
    + r")\s*\)"
)


def parse_box(ans: str) -> list[float] | None:
    """The box [x1, y1, x2, y2] on Qwen3-VL's 0 to 1000 scale with its corners ordered, or None."""
    for pat in (_BBOX2D, _LIST4, _PAIRS):
        m = pat.search(ans)
        if m:
            x1, y1, x2, y2 = (float(v) for v in m.groups())
            return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    return None


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score_refcoco(
    ans: str | None, gt_xyxy: Sequence[float], img_size: Sequence[int], iou_min: float = 0.5
) -> dict[str, Any]:
    """Score a box answer given on a scale of 0 to 1000. It is correct when its IoU with the gold box is at least
    `iou_min`."""
    box = parse_box(ans) if ans else None
    if box is None:
        return {
            "pred": None,
            "correct": False,
            "score": 0.0,
            "parsed": False,
            "iou": 0.0,
            "box_rel": None,
            "box_out_of_range": None,
            "scorer": SCORER_VERSION,
        }
    W, H = img_size
    px = [box[0] * W / 1000.0, box[1] * H / 1000.0, box[2] * W / 1000.0, box[3] * H / 1000.0]
    iou = box_iou(px, gt_xyxy)
    return {
        "pred": json.dumps([round(v, 1) for v in box]),
        "correct": iou >= iou_min,
        "score": float(iou >= iou_min),
        "parsed": True,
        "iou": round(iou, 4),
        "box_rel": [round(v, 1) for v in box],
        "box_out_of_range": any(v > 1000 for v in box),
        "scorer": SCORER_VERSION,
    }


# ----------------------------------------------------------------------------- VQA accuracy (TextVQA)

_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "Im": "I'm",
    "Ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "oclock": "o'clock",
    "shant": "shan't",
    "shed": "she'd",
    "shes": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "somebodys": "somebody's",
    "someones": "someone's",
    "thats": "that's",
    "thered": "there'd",
    "theres": "there's",
    "theyd": "they'd",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "wasnt": "wasn't",
    "wed": "we'd",
    "weve": "we've",
    "werent": "weren't",
    "whats": "what's",
    "whens": "when's",
    "wheres": "where's",
    "whos": "who's",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "yall": "y'all",
    "youd": "you'd",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}
_NUMBER_WORDS = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_ARTICLES = {"a", "an", "the"}
_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
_PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]


def vqa_normalize(text: str) -> str:
    """The official VQA evaluation's answer processing (processPunctuation, then processDigitArticle)."""
    t = text.replace("\n", " ").replace("\t", " ").strip()
    out = t
    for p in _PUNCT:
        if (p + " " in t or " " + p in t) or _COMMA_STRIP.search(t) is not None:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    out = _PERIOD_STRIP.sub("", out)
    words = []
    for w in out.lower().split():
        w = _NUMBER_WORDS.get(w, w)
        if w not in _ARTICLES:
            words.append(_CONTRACTIONS.get(w, w))
    return " ".join(words)


def vqa_matches(pred: str, refs: Sequence[str]) -> int:
    """How many references give the answer, after the official normalisation."""
    p = vqa_normalize(pred)
    return sum(1 for r in refs if vqa_normalize(r) == p)


def vqa_accuracy(pred: str, refs: Sequence[str]) -> float:
    """The TextVQA accuracy of a prediction. Each reference is left out in turn, the score is min(1, matches among
    the others / 3), and the scores are averaged."""
    p = vqa_normalize(pred)
    norm = [vqa_normalize(r) for r in refs]
    accs = []
    for i in range(len(norm)):
        others = norm[:i] + norm[i + 1 :]
        accs.append(min(1.0, sum(1 for r in others if r == p) / 3.0))
    return sum(accs) / len(accs) if accs else 0.0


def score_textvqa(ans: str | None, refs: Sequence[str]) -> dict[str, Any]:
    if not ans:
        return {"pred": None, "correct": False, "score": 0.0, "parsed": False, "scorer": SCORER_VERSION}
    pred = short_answer(ans)
    acc = vqa_accuracy(pred, refs)
    return {
        "pred": pred[:200],
        "correct": vqa_matches(pred, refs) >= 3,
        "score": round(acc, 4),
        "parsed": bool(pred),
        "scorer": SCORER_VERSION,
    }


# ----------------------------------------------------------------------------- counts (CountBenchQA)

_WORD_NUMS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}
_COUNT = re.compile(r"\b(\d+|" + "|".join(_WORD_NUMS) + r")\b", re.IGNORECASE)


def parse_count(ans: str) -> int | None:
    found = _COUNT.findall(short_answer(ans))
    if not found:
        return None
    v = found[-1].lower()
    return int(v) if v.isdigit() else _WORD_NUMS[v]


def score_countbench(ans: str | None, gold: int) -> dict[str, Any]:
    n = parse_count(ans) if ans else None
    ok = n is not None and n == int(gold)
    return {
        "pred": None if n is None else str(n),
        "correct": ok,
        "score": float(ok),
        "parsed": n is not None,
        "scorer": SCORER_VERSION,
    }


# ----------------------------------------------------------------------------- relaxed accuracy (ChartQA)


def _to_float(text: str) -> float | None:
    try:
        return float(text.rstrip("%")) / 100.0 if text.endswith("%") else float(text)
    except ValueError:
        return None


def relaxed_correct(target: str, pred: str, tol: float = 0.05) -> bool:
    """pix2struct's relaxed_correctness."""
    p, t = _to_float(pred), _to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= tol
    return pred.lower() == target.lower()


def _magnitude(text: str) -> float | None:
    """The number as written, a "%" read as a unit: "56.6%" -> 56.6."""
    try:
        return float(text.removesuffix("%"))
    except ValueError:
        return None


def vlmeval_relaxed(gold: str, answer: str, max_relative_change: float = 0.05) -> bool:
    """VLMEvalKit's relaxed_correctness (vlmeval/dataset/utils/vqa_eval.py, commit fb1923f, Apache-2.0), applied as
    its ChartQA evaluation applies it, to the stripped prediction. Unlike relaxed_correct above, a zero target
    needs a zero prediction."""
    prediction, target = str(answer).strip(), str(gold)
    p, t = _to_float(prediction), _to_float(target)
    if p is not None and t is not None:
        if t == 0:
            return p == 0
        return abs(p - t) / abs(t) <= max_relative_change
    return prediction.lower() == target.lower()


def score_chartqa(ans: str | None, gold: str, tol: float = 0.05) -> dict[str, Any]:
    """Score a chart answer. `official` is pix2struct's relaxed accuracy, where numbers may differ by 5 %. `correct`
    also accepts a numeric gold when the answer holds exactly one number that matches it (with or without a
    percent sign), and a text answer that differs only in case or a final period."""
    if not ans:
        return {
            "pred": None,
            "correct": False,
            "score": 0.0,
            "parsed": False,
            "official": False,
            "scorer": SCORER_VERSION,
        }
    gold = str(gold).strip()
    pred = short_answer(ans)
    official = relaxed_correct(gold, pred, tol)
    ok = official
    if not ok and _to_float(gold) is not None:
        nums = re.findall(r"-?\d+(?:\.\d+)?%?", pred.replace(",", ""))
        if len(nums) == 1:
            p, t = _magnitude(nums[0]), _magnitude(gold)
            ok = relaxed_correct(gold, nums[0], tol) or (p is not None and bool(t) and abs(p - t) / abs(t) <= tol)
    elif not ok:
        ok = pred.rstrip(".").strip().lower() == gold.rstrip(".").strip().lower()
    return {
        "pred": pred[:200],
        "correct": ok,
        "score": float(ok),
        "parsed": bool(pred),
        "official": bool(official),
        "scorer": SCORER_VERSION,
    }


# ----------------------------------------------------------------------------- scoring stored rows again

# The scorer version in which each dataset's scoring last changed. A stored row from an older version is scored
# again from its output text. Other rows are kept as stored (RefCOCO rows do not keep the image size, and its
# scoring has not changed).
LAST_CHANGE = {"refcoco": 1, "countbench": 1, "textvqa": 2, "chartqa": 2}


def item_from_row(r: dict[str, Any]) -> dict[str, Any]:
    """The scorer's view of an item, rebuilt from a stored results row (not RefCOCO, which needs the image size)."""
    extra = {"dataset": r["dataset"]}
    if r.get("answer_format"):
        extra["answer_format"] = r["answer_format"]
    return {
        "row_extra": extra,
        "answer": r["gold"],
        "answer_whole": r.get("answer_whole", r.get("model_key") == "instruct"),
    }


def needs_rescoring(r: dict[str, Any]) -> bool:
    return int(r.get("scorer") or 1) < LAST_CHANGE.get(r.get("dataset"), 1)


def rescore_row(r: dict[str, Any], text: str) -> dict[str, Any]:
    """`r` scored with the current scorer from its output `text`. The stored score and correctness are kept as
    `stored_score` / `stored_correct` (and the stored version as `stored_scorer`)."""
    sc = score_wherewhat(item_from_row(r), plain_text(text, r.get("answer_format")))
    out = {
        **r,
        "stored_score": r.get("score"),
        "stored_correct": r.get("correct"),
        "stored_scorer": int(r.get("scorer") or 1),
    }
    out.update({k: v for k, v in sc.items() if k != "pred"})
    out["extracted_answer"] = sc.get("pred")
    out["correct"] = bool(sc.get("correct"))
    return out


# ----------------------------------------------------------------------------- dispatch


def score_wherewhat(item: dict[str, Any], text: str) -> dict[str, Any]:
    """Score one reply with the scorer of the item's dataset."""
    ds = (item.get("row_extra") or {}).get("dataset")
    ans = answer_text(text, bool(item.get("answer_whole")))
    if ds == "refcoco":
        return score_refcoco(ans, item["answer"], item["meta"]["img_size"])
    if ds == "textvqa":
        return score_textvqa(ans, item["answer"])
    if ds == "countbench":
        return score_countbench(ans, item["answer"])
    if ds == "chartqa":
        gold = str(item["answer"]).strip()
        whole = ans
        if ans and (item.get("row_extra") or {}).get("answer_format") == "glm":
            whole = last_boxed(ans) or ans  # GLM marks its final answer with a box (see answer_format)
        return {**score_chartqa(ans, gold), "vlmeval_correct": bool(whole) and vlmeval_relaxed(gold, whole)}
    raise ValueError(f"score_wherewhat: unknown dataset {ds!r}")


__all__ = [
    "LAST_CHANGE",
    "SCORER_VERSION",
    "answer_text",
    "box_iou",
    "item_from_row",
    "needs_rescoring",
    "parse_box",
    "parse_count",
    "relaxed_correct",
    "rescore_row",
    "score_chartqa",
    "score_countbench",
    "score_refcoco",
    "score_textvqa",
    "score_wherewhat",
    "short_answer",
    "vlmeval_relaxed",
    "vqa_accuracy",
    "vqa_matches",
    "vqa_normalize",
]
