"""E022 (gate G23): E013's image cutoffs, on a view that FastV pruned from the start.

The items are the problems that both G11's full run and G11's FastV run finished. The reference (answer, trace
length and token ids) is G11's FastV run, so t = floor(lambda x T_ref) and "changed" stay within the pruned
method. FastV keeps its set of 1/3 until step t, and then the whole image is hidden (policy `fastv_cutoff`)."""
from __future__ import annotations

import importlib.util
import json
import math

from cuekeep.eval.gate_analysis import load_rows
from cuekeep.conditions.runner import require_finished, resolve_condition, run_condition
from cuekeep.eval.scoring import score_item
from cuekeep.tracking import REPO_ROOT
from cuekeep.tracking.config import display_path, resolve_path
from cuekeep.tracking.records import read_jsonl_gz


def e013():
    path = REPO_ROOT / "experiments" / "E013-mathverse-image-cutoff-timing" / "run.py"
    spec = importlib.util.spec_from_file_location("_run_e013", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def select_items(cfg: dict) -> tuple:
    """The problems both of G11's runs finished, with the FastV run as their reference."""
    items, info = e013().select_items(cfg, "vd")                  # G11's full run finished these
    src = resolve_path(cfg["ref_run"])
    require_finished(src, "E022 takes its references from G11's FastV run")
    rc = json.loads((src / "run_config.json").read_text())
    if rc["condition"]["kind"] != "fastv":
        raise ValueError(f"ref_run must be a FastV run, got {rc['condition']['name']}")
    rows = {r["id"]: r for r in load_rows(src)}      # answers read by the same scorer as this run's answers
    tok = src / "tokens.jsonl.gz"
    tokens = {d["id"]: d["tokens"] for d in read_jsonl_gz(tok)[0]} if tok.exists() else {}
    only_finished = cfg.get("only_finished", True)
    chosen = [it for it in items if it["id"] in rows and not (only_finished and rows[it["id"]]["hit_cap"])]
    for it in chosen:
        r = rows[it["id"]]
        it["ref"] = {"pred": r["extracted_answer"], "output_tokens": r["output_tokens"], "tokens": tokens.get(it["id"])}
    info.update(ref_run=str(display_path(src)), items_selected=len(chosen))
    return chosen, info


def main(cfg: dict, run) -> dict:
    """Run one cutoff condition on the FastV view."""
    spec = resolve_condition(cfg)
    items, info = select_items(cfg)
    if cfg.get("item_limit"):
        items = items[:int(cfg["item_limit"])]
    frac = float(spec["from_frac"])
    for it in items:
        it["mask_from_step"] = int(math.floor(frac * it["ref"]["output_tokens"]))
        it["mask_from_frac"] = frac
    print(f"[E022] {spec['name']}: {info['items_selected']} problems, FastV then no image from {frac:g}·T", flush=True)
    out = run_condition(cfg, run, items, score_item)
    out.update(info)
    out["arm"] = "vd"
    return out
