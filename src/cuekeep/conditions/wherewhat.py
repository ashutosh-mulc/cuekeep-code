"""One condition of the "where vs what" gates (E016–E020): a model, a dataset and a method.

A condition preset names its `dataset` (refcoco, textvqa, countbench, chartqa) and its `model` (a key of the
config's `models` block; `thinking` is the config's own `model`, `instruct` overrides the id and the cap). Each
experiment's run.py calls `main`. The items are the seeded sample of cuekeep.data.wherewhat, the same in every
condition of every gate; the scorer is cuekeep.eval.wherewhat_scoring.
"""
from __future__ import annotations

from typing import Any, Dict

from ..data.wherewhat import load_wherewhat
from ..eval.scoring import score_item
from .runner import resolve_condition, run_condition


def condition_setup(cfg: Dict[str, Any], run_dir=None) -> Dict[str, Any]:
    """The condition's spec, with cfg['model'] set to its model (in place). Checked before any model loads.
    `run_dir`: this condition's folder (a sibling run named by keep_ratio_from_run is found beside it)."""
    spec = resolve_condition(cfg, run_dir)
    ds = spec.get("dataset")
    if ds not in (cfg.get("datasets") or {}):
        raise ValueError(f"condition {spec['name']}: dataset {ds!r} is not in the config's datasets block")
    key = spec.get("model", "thinking")
    models = cfg.get("models") or {}
    if key != "thinking" and key not in models:
        raise ValueError(f"condition {spec['name']}: model {key!r} is not in the config's models block")
    over = dict(models.get(key) or {})
    over.pop("answer_whole", None)
    cfg["model"] = {**cfg["model"], **over}
    spec["answer_whole"] = bool((models.get(key) or {}).get("answer_whole", False))
    return spec


def main(cfg: Dict[str, Any], run) -> Dict[str, Any]:
    from pathlib import Path
    spec = condition_setup(cfg, Path(run.dir))
    ds = spec["dataset"]
    items = load_wherewhat(ds, cfg["datasets"][ds])
    if cfg.get("item_limit"):                       # `./ck smoke` only
        items = items[:int(cfg["item_limit"])]
    for it in items:
        it["answer_whole"] = spec["answer_whole"]
        it["row_extra"] = {**it["row_extra"], "model_key": spec.get("model", "thinking")}
    print(f"[where-what] {spec['name']}: {cfg['model']['id']} on {ds}, {len(items)} items, "
          f"cap {cfg['model'].get('max_new_tokens')}", flush=True)
    out = run_condition(cfg, run, items, score_item)
    rows = [r for r in _rows(run)]
    out.update(dataset=ds, model_key=spec.get("model", "thinking"), model_id=cfg["model"]["id"],
               mean_score=(sum(r.get("score", 0.0) for r in rows) / len(rows)) if rows else float("nan"))
    return out


def _rows(run):
    from pathlib import Path

    from ..tracking.records import read_jsonl
    return read_jsonl(Path(run.dir) / "results.jsonl")[0]
