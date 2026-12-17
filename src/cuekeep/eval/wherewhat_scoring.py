"""Scorers of the "where vs what" gates (E016–E020). Every scorer returns `score` (the item's metric, 0–1),
`correct` (bool), `pred` (what was read from the answer) and `parsed`.

The answer is the text after `</think>` (a Thinking trace that never closed has no answer and scores 0), or
the whole output for a model without a thinking phase (Instruct; the item carries `answer_whole`). From it,
`short_answer` takes the content of the last \\boxed{...}, else what follows a final "answer is / answer:",
else the last non-empty line, without markdown emphasis or a trailing full stop.

  refcoco     Acc@IoU ≥ 0.5. The box is the first `"bbox_2d": [x1, y1, x2, y2]` in the answer, else the first
              bracketed list of four numbers, else "(x1, y1), (x2, y2)". Qwen3-VL gives coordinates relative
              to the image on a 0–1000 scale (Qwen3-VL grounding cookbook, checked 2026-12-17); they are scaled
              to pixels by W/1000 and H/1000 and swapped if reversed, as the cookbook does.
              `box_out_of_range` flags a box with a coordinate above 1000 (absolute pixels by mistake).
  textvqa     The official VQA accuracy: the mean over the 10 leave-one-out subsets of the 9 other references
              of min(1, matches / 3), after the official answer normalisation (punctuation, number words,
              articles, contractions; the contraction table holds the common entries, not all of them).
              `correct` = score ≥ 1 (three references agree with the answer).
  countbench  Exact count: the last integer (digits or a number word up to twenty) of the short answer.
  chartqa     Relaxed accuracy (pix2struct's `relaxed_correctness`): numeric within 5 % of a non-zero
              reference ("%" read as /100), else an exact case-insensitive string match. If that fails and the
              reference is a number, the short answer's only number is tried too (a unit or a currency sign
              around the value).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from .scoring import last_boxed

# ----------------------------------------------------------------------------- the answer text

_EMPH = re.compile(r"(\*\*|__|`)")
_ANS = re.compile(r"(?:final answer|the answer|answer)\s*(?:is\s*:?|:)\s*(.+)", re.IGNORECASE)


def answer_text(text: str, whole: bool = False) -> Optional[str]:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip() if whole else None


def short_answer(ans: str) -> str:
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
_BBOX2D = re.compile(r'"?bbox_2d"?\s*:\s*\[\s*(' + _NUM + r')\s*,\s*(' + _NUM + r')\s*,\s*(' + _NUM + r')\s*,\s*('
                     + _NUM + r')\s*\]')
_LIST4 = re.compile(r"\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\]")
_PAIRS = re.compile(r"\(\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\)\s*[,;]?\s*(?:to|and|-)?\s*\(\s*(" + _NUM
                    + r")\s*,\s*(" + _NUM + r")\s*\)")


def parse_box(ans: str) -> Optional[List[float]]:
    """[x1, y1, x2, y2] as written (Qwen3-VL: 0–1000 relative), corners ordered; None if no box is found."""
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


def score_refcoco(ans: Optional[str], gt_xyxy: Sequence[float], img_size: Sequence[int],
                  iou_min: float = 0.5) -> Dict[str, Any]:
    box = parse_box(ans) if ans else None
    if box is None:
        return {"pred": None, "correct": False, "score": 0.0, "parsed": False, "iou": 0.0, "box_rel": None,
                "box_out_of_range": None}
    W, H = img_size
    px = [box[0] * W / 1000.0, box[1] * H / 1000.0, box[2] * W / 1000.0, box[3] * H / 1000.0]
    iou = box_iou(px, gt_xyxy)
    return {"pred": json.dumps([round(v, 1) for v in box]), "correct": iou >= iou_min, "score": float(iou >= iou_min),
            "parsed": True, "iou": round(iou, 4), "box_rel": [round(v, 1) for v in box],
            "box_out_of_range": any(v > 1000 for v in box)}


# ----------------------------------------------------------------------------- VQA accuracy (TextVQA)

_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't",
    "havent": "haven't", "hed": "he'd", "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
    "Im": "I'm", "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itll": "it'll", "let's": "let's",
    "maam": "ma'am", "mightnt": "mightn't", "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
    "neednt": "needn't", "oclock": "o'clock", "shant": "shan't", "shed": "she'd", "shes": "she's",
    "shouldve": "should've", "shouldnt": "shouldn't", "somebodys": "somebody's", "someones": "someone's",
    "thats": "that's", "thered": "there'd", "theres": "there's", "theyd": "they'd", "theyll": "they'll",
    "theyre": "they're", "theyve": "they've", "wasnt": "wasn't", "wed": "we'd", "weve": "we've",
    "werent": "weren't", "whats": "what's", "whens": "when's", "wheres": "where's", "whos": "who's",
    "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't", "yall": "y'all",
    "youd": "you'd", "youll": "you'll", "youre": "you're", "youve": "you've",
}
_NUMBER_WORDS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                 "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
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


def vqa_accuracy(pred: str, refs: Sequence[str]) -> float:
    p = vqa_normalize(pred)
    norm = [vqa_normalize(r) for r in refs]
    accs = []
    for i in range(len(norm)):
        others = norm[:i] + norm[i + 1:]
        accs.append(min(1.0, sum(1 for r in others if r == p) / 3.0))
    return sum(accs) / len(accs) if accs else 0.0


def score_textvqa(ans: Optional[str], refs: Sequence[str]) -> Dict[str, Any]:
    if not ans:
        return {"pred": None, "correct": False, "score": 0.0, "parsed": False}
    pred = short_answer(ans)
    acc = vqa_accuracy(pred, refs)
    return {"pred": pred[:200], "correct": acc >= 1.0 - 1e-9, "score": round(acc, 4), "parsed": bool(pred)}


# ----------------------------------------------------------------------------- counts (CountBenchQA)

_WORD_NUMS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_COUNT = re.compile(r"\b(\d+|" + "|".join(_WORD_NUMS) + r")\b", re.IGNORECASE)


def parse_count(ans: str) -> Optional[int]:
    found = _COUNT.findall(short_answer(ans))
    if not found:
        return None
    v = found[-1].lower()
    return int(v) if v.isdigit() else _WORD_NUMS[v]


def score_countbench(ans: Optional[str], gold: int) -> Dict[str, Any]:
    n = parse_count(ans) if ans else None
    ok = n is not None and n == int(gold)
    return {"pred": None if n is None else str(n), "correct": ok, "score": float(ok), "parsed": n is not None}


# ----------------------------------------------------------------------------- relaxed accuracy (ChartQA)

def _to_float(text: str) -> Optional[float]:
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


def score_chartqa(ans: Optional[str], gold: str, tol: float = 0.05) -> Dict[str, Any]:
    if not ans:
        return {"pred": None, "correct": False, "score": 0.0, "parsed": False}
    pred = short_answer(ans)
    ok = relaxed_correct(gold, pred, tol)
    if not ok and _to_float(gold) is not None:
        nums = re.findall(r"-?\d+(?:\.\d+)?%?", pred.replace(",", ""))
        if len(nums) == 1:
            ok = relaxed_correct(gold, nums[0], tol)
    return {"pred": pred[:200], "correct": ok, "score": float(ok), "parsed": bool(pred)}


# ----------------------------------------------------------------------------- dispatch

def score_wherewhat(item: Dict[str, Any], text: str) -> Dict[str, Any]:
    ds = (item.get("row_extra") or {}).get("dataset")
    ans = answer_text(text, bool(item.get("answer_whole")))
    if ds == "refcoco":
        return score_refcoco(ans, item["answer"], item["meta"]["img_size"])
    if ds == "textvqa":
        return score_textvqa(ans, item["answer"])
    if ds == "countbench":
        return score_countbench(ans, item["answer"])
    if ds == "chartqa":
        return score_chartqa(ans, item["answer"])
    raise ValueError(f"score_wherewhat: unknown dataset {ds!r}")


__all__ = ["answer_text", "short_answer", "parse_box", "box_iou", "vqa_normalize", "vqa_accuracy", "parse_count",
           "relaxed_correct", "score_wherewhat", "score_refcoco", "score_textvqa", "score_countbench",
           "score_chartqa"]
