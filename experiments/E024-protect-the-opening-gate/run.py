"""E024, E025 and E026 (gates G25 to G27): free generation on MathVerse with the whole image for the opening of the
trace and FastV after it, against FastV at the same visible budget. Each run is one condition, and
`./ck analyze` gives the verdict."""
from __future__ import annotations

from cuekeep.conditions.runner import run_condition
from cuekeep.data.mathverse import load_mathverse
from cuekeep.eval.scoring import score_item


def main(cfg: dict, run) -> dict:
    items = load_mathverse(cfg["dataset"])
    spec = cfg["conditions"][cfg["condition"]]
    if spec["kind"] == "region_mask":                     # the image hidden from this decode step on, in every problem
        for it in items:
            it["mask_from_step"] = int(spec["from_step"])
    return run_condition(cfg, run, items, score_item)
