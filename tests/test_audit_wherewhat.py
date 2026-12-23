"""scripts/audit_wherewhat.py: the lenient ChartQA rules, the mask summary and the rescoring comparison.

The ChartQA cases are answers that E016's Full runs gave (2026-12-22 audit), plus near misses that must stay wrong."""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("audit_wherewhat", REPO / "scripts" / "audit_wherewhat.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


@pytest.mark.parametrize("gold, answer, rule", [
    ("56.6", "56.6%", "percent sign"),
    ("30", "The share is 30%.", "percent sign"),
    ("U.S.", "U.S.", "trailing period"),
    ("2.13", "62/29", "unevaluated expr."),
    ("27029", "35283-8254=27029", "unevaluated expr."),
    ("Democrat (scores 60 to 100)", "Democrat", "parenthetical gold"),
    ("[42.47, 54.91]", "42.47%,54.91%", "list gold"),
    ("[Lithuania, Saudi Arabia]", "Lithuania Saudi Arabia", "list gold"),
    ("[2015, 2016]", "2015 and 2016", "list gold"),
])
def test_lenient_rule_rescues_format_only_misses(gold, answer, rule):
    assert audit.chartqa_lenient_rule(gold, answer) == rule


@pytest.mark.parametrize("gold, answer", [
    ("45", "60%"),                   # a different number stays wrong
    ("28568", "35283-8254=27029"),   # 5.4 % off
    ("[2015, 2016]", "2015"),        # one element only (5 % tolerance would have matched 2016 too)
    ("[2015, 2016]", "2018"),
    ("Democrat (scores 60 to 100)", "Republican"),
    ("U.S.", "UK."),
    ("Yes", "No"),
])
def test_lenient_rule_keeps_real_errors_wrong(gold, answer):
    assert audit.chartqa_lenient_rule(gold, answer) is None


def test_mask_summary():
    assert audit.mask_summary([{"masked_calls": 34 * n, "output_tokens": n} for n in (1, 7, 8192)]) == "34"
    assert audit.mask_summary([{"masked_calls": 0, "output_tokens": 5}]) == "0"
    mixed = audit.mask_summary([{"masked_calls": 34 * 3, "output_tokens": 3}, {"masked_calls": 36 * 2, "output_tokens": 2}])
    assert mixed == "34 x1, 36 x1"


def _refcoco_row(score: float, iou: float) -> dict:
    # a 640 x 480 image, with the gold box in pixels and on Qwen's scale of 0 to 1000
    return {"id": "refcoco-1", "dataset": "refcoco", "model_key": "thinking", "gold": [64.0, 48.0, 320.0, 240.0],
            "gt_box_rel": [100.0, 100.0, 500.0, 500.0], "score": score, "parsed": True, "correct": score == 1.0,
            "iou": iou, "prediction": '{"bbox_2d": [100, 100, 500, 500]}'}


def test_rescore_agrees_and_flags_a_changed_score():
    text = 'thinking</think>\n{"bbox_2d": [100, 100, 500, 500]}'
    assert audit.rescore([_refcoco_row(1.0, 1.0)], {"refcoco-1": text}) == []
    bad = audit.rescore([_refcoco_row(0.0, 0.3)], {"refcoco-1": text})
    assert len(bad) == 1 and "score 0.0 -> 1.0" in bad[0] and "iou" in bad[0]
