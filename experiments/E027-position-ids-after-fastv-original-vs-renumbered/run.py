"""E027 runner. One condition is one model, one dataset and one arm (the full image, FastV with the original
position ids, or FastV with renumbered ids)."""
from __future__ import annotations

from pathlib import Path

from cuekeep.conditions.runner import run_condition
from cuekeep.conditions.wherewhat import condition_setup
from cuekeep.data.mathverse import load_mathverse
from cuekeep.data.wherewhat import load_wherewhat
from cuekeep.eval.scoring import score_item


def main(cfg, run):
    spec = condition_setup(cfg, Path(run.dir))
    ds, model_key = spec["dataset"], spec.get("model", "thinking")
    block = cfg["datasets"][ds]
    items = load_mathverse(block) if ds == "mathverse" else load_wherewhat(ds, block)
    if cfg.get("item_limit"):                       # `./ck smoke` only
        items = items[:int(cfg["item_limit"])]
    extra = {"model_key": model_key, "answer_whole": spec["answer_whole"]}
    if cfg["model"].get("answer_format"):           # GLM's answer and box tags (cuekeep.eval.answer_format)
        extra["answer_format"] = cfg["model"]["answer_format"]
    for it in items:
        it["answer_whole"] = spec["answer_whole"]
        it["row_extra"] = {**it["row_extra"], **extra}
    print(f"[E027] {spec['name']}: {cfg['model']['id']} on {ds}, {len(items)} items, "
          f"cap {cfg['model'].get('max_new_tokens')}", flush=True)
    return run_condition(cfg, run, items, score_item)
