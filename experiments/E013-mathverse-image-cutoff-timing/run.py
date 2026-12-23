"""E013 (gate G14): hide the whole image from decode step t on, on MathVerse problems that G11's full run finished.

Items, prompts and dataset settings come from G11's full run of the condition's arm (`source_runs.<arm>`), so
the problems and prompts are exactly G11's. The reference answer, trace length T_ref and token ids are that
run's too. The mask starts at t = floor(from_frac x T_ref). Each run is one condition (`./ck run E013`)."""
from __future__ import annotations

import json
import math

from cuekeep.eval.gate_analysis import load_rows
from cuekeep.conditions.runner import require_finished, resolve_condition, run_condition
from cuekeep.data.mathverse import load_mathverse
from cuekeep.eval.scoring import score_item
from cuekeep.tracking.config import display_path, resolve_path
from cuekeep.tracking.records import read_jsonl_gz


def select_items(cfg: dict, arm: str) -> tuple:
    """G11's items for `arm` whose full trace finished (did not hit the cap), each with its reference."""
    src_name = (cfg.get("source_runs") or {}).get(arm)
    if not src_name:
        raise ValueError(f"set source_runs.{arm}=<G11's {arm} full run folder> in the config")
    src = resolve_path(src_name)
    why = f"E013 takes its {arm} items, reference answers and trace lengths from G11's full run"
    require_finished(src, why)
    rc = json.loads((src / "run_config.json").read_text())
    if rc["condition"]["kind"] != "full":
        raise ValueError(f"source_runs.{arm} must be a full-condition run, got {rc['condition']['name']}")
    rows = load_rows(src)          # reference answers read by the same scorer as this run's answers
    by_id = {r["id"]: r for r in rows}
    arms = {r.get("arm") for r in rows}
    if arms != {arm}:
        raise ValueError(f"source_runs.{arm} ({display_path(src)}) holds arm(s) {sorted(map(str, arms))}, not {arm}")

    items = load_mathverse(rc["config"]["dataset"])          # G11's own dataset settings: same problems, same prompts
    missing = [it["id"] for it in items if it["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} items are not in {display_path(src)}/results.jsonl, e.g. {missing[:3]}")

    tok_file = src / "tokens.jsonl.gz"
    tokens = {d["id"]: d["tokens"] for d in read_jsonl_gz(tok_file)[0]} if tok_file.exists() else None
    if tokens is None:
        print(f"[E013] {display_path(tok_file)} not found: the prefix check (prefix_match) is skipped", flush=True)

    only_finished = cfg.get("only_finished", True)
    chosen = [it for it in items if not (only_finished and by_id[it["id"]]["hit_cap"])]
    for it in chosen:
        r = by_id[it["id"]]
        it["ref"] = {"pred": r["extracted_answer"], "output_tokens": r["output_tokens"],
                     "tokens": tokens.get(it["id"]) if tokens is not None else None}
    info = {"source_run": str(display_path(src)), "source_items": len(items), "items_selected": len(chosen),
            "ref_tokens_available": tokens is not None}
    return chosen, info


def main(cfg: dict, run) -> dict:
    """Run one condition on the problems taken from G11's full run."""
    spec = resolve_condition(cfg)
    arm = spec.get("arm", "vd")
    items, info = select_items(cfg, arm)
    if cfg.get("item_limit"):                                # `./ck smoke E013` only: the first few problems
        items = items[:int(cfg["item_limit"])]
        info["item_limit"] = int(cfg["item_limit"])
    if spec["kind"] == "region_mask":
        frac = float(spec["from_frac"])
        for it in items:
            it["mask_from_step"] = int(math.floor(frac * it["ref"]["output_tokens"]))
            it["mask_from_frac"] = frac
    print(f"[E013] {spec['name']}: arm {arm}, {info['items_selected']} of {info['source_items']} items "
          f"(G11's full run finished them) from {info['source_run']}", flush=True)
    out = run_condition(cfg, run, items, score_item)
    out.update(info)
    out["arm"] = arm
    return out
