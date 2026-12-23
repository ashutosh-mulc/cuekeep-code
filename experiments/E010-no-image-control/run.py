"""E010 (gate G11): the MathVerse no image control. Each run is one condition (`condition=`) and one version arm
(`dataset.version=`). `./ck analyze E010` gives the verdict across runs."""
from __future__ import annotations

from cuekeep.conditions.runner import run_condition
from cuekeep.data.mathverse import load_mathverse
from cuekeep.eval.scoring import score_item


def main(cfg: dict, run) -> dict:
    items = load_mathverse(cfg["dataset"])
    out = run_condition(cfg, run, items, score_item)
    out["arm"] = items[0]["row_extra"]["arm"] if items else None
    return out
