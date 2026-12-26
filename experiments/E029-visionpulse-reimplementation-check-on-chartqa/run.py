"""E029 runner. One condition is one model and one view of ChartQA: the whole image, VisionPulse, no image or FastV.
`./ck analyze` gives the G29 verdict."""
from __future__ import annotations

from pathlib import Path

from cuekeep.conditions.runner import run_condition
from cuekeep.conditions.wherewhat import condition_setup
from cuekeep.data.wherewhat import load_wherewhat
from cuekeep.eval.scoring import score_item


def main(cfg: dict, run) -> dict:
    spec = condition_setup(cfg, Path(run.dir))
    items = load_wherewhat("chartqa", cfg["datasets"]["chartqa"])
    if cfg.get("item_limit"):                       # `./ck smoke` only
        items = items[:int(cfg["item_limit"])]
    extra = {"model_key": spec.get("model", "thinking"), "answer_whole": spec["answer_whole"]}
    if cfg["model"].get("answer_format"):           # GLM's answer tags (cuekeep.eval.answer_format)
        extra["answer_format"] = cfg["model"]["answer_format"]
    for it in items:
        it["answer_whole"] = spec["answer_whole"]
        it["row_extra"] = {**it["row_extra"], **extra}
    print(f"[E029] {spec['name']}: {cfg['model']['id']} on chartqa, {len(items)} items, "
          f"cap {cfg['model'].get('max_new_tokens')}, decoding {cfg['model'].get('decoding')}", flush=True)
    return run_condition(cfg, run, items, score_item)
