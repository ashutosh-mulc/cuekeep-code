"""E028 runner. One condition is one model, one benchmark and one view: the whole image, the image hidden from every
generated token (the prompt still reads it), or a gray image. `./ck analyze` gives the G28 verdict."""
from __future__ import annotations

from pathlib import Path

from cuekeep.conditions.runner import run_condition
from cuekeep.conditions.wherewhat import condition_setup
from cuekeep.data.mathverse import load_mathverse
from cuekeep.data.mmstar import load_mmstar
from cuekeep.eval.scoring import score_item

LOADERS = {"mathverse": load_mathverse, "mmstar": load_mmstar}


def main(cfg: dict, run) -> dict:
    spec = condition_setup(cfg, Path(run.dir))
    ds = spec["dataset"]
    items = LOADERS[ds](cfg["datasets"][ds])
    if cfg.get("item_limit"):                       # `./ck smoke` only
        items = items[:int(cfg["item_limit"])]
    extra = {"model_key": spec.get("model", "thinking"), "answer_whole": spec["answer_whole"]}
    if cfg["model"].get("answer_format"):           # GLM's answer tags (cuekeep.eval.answer_format)
        extra["answer_format"] = cfg["model"]["answer_format"]
    for it in items:
        it["answer_whole"] = spec["answer_whole"]
        it["row_extra"] = {**it["row_extra"], **extra}
        if spec["kind"] == "region_mask":
            it["mask_from_step"] = int(spec["from_step"])
    print(f"[E028] {spec['name']}: {cfg['model']['id']} on {ds}, {len(items)} items, "
          f"cap {cfg['model'].get('max_new_tokens')}", flush=True)
    return run_condition(cfg, run, items, score_item)
