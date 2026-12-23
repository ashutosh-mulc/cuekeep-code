"""E012 (gate G13): hide the edited mark's tokens from step t onward and see whether the answer changes.

Items come from G12's `full` run (`source_run`): the first `n_items` pairs it answered right on both images,
using the edited image. The mask starts at t = floor(from_frac x T_ref), where T_ref is that run's trace length
for the image. The reference answer and tokens come from that run too. Each run is one condition."""
from __future__ import annotations

import gzip
import json
import math

from cuekeep.conditions.runner import require_finished, resolve_condition, run_condition
from cuekeep.data.chart_pairs import load_pairs, pair_items
from cuekeep.eval.scoring import score_item
from cuekeep.tracking import resolve_path as _abs


def select_items(cfg: dict) -> tuple:
    """The items of G13: pairs that G12's full run answered right, with their reference traces."""
    if not cfg.get("source_run"):
        raise ValueError("set source_run=<G12 full run dir> (runs/E011-counterfactual-chart-pairs/full)")
    src = _abs(cfg["source_run"])
    require_finished(src, "G13 takes its items, reference answers and trace lengths from G12's full run")
    rc = json.loads((src / "run_config.json").read_text())
    if rc["condition"]["kind"] != "full":
        raise ValueError(f"source_run must be a full-condition run, got {rc['condition']['name']}")
    pdir = _abs(cfg["pairs_dir"])
    if _abs(rc["config"]["pairs_dir"]).resolve() != pdir.resolve():
        raise ValueError(f"source_run used pairs {rc['config']['pairs_dir']}, this config has {cfg['pairs_dir']}")
    rows = {r["id"]: r for r in (json.loads(l) for l in (src / "results.jsonl").read_text().splitlines() if l.strip())}
    with gzip.open(src / "tokens.jsonl.gz", "rt") as fh:
        toks = {d["id"]: d["tokens"] for d in map(json.loads, fh)}
    role = cfg.get("role", "edit")
    chosen, considered = [], 0
    for p in load_pairs(str(pdir)):
        o, e = rows.get(f"{p['pair_id']}-orig"), rows.get(f"{p['pair_id']}-edit")
        if o is None or e is None:
            continue
        considered += 1
        if cfg.get("require_correct_both", True) and not (o["correct"] and e["correct"]):
            continue
        chosen.append(p)
        if len(chosen) >= int(cfg["n_items"]):
            break
    items = pair_items(chosen, str(pdir), roles=(role,))
    for it in items:
        r = rows[it["id"]]
        it["ref"] = {"pred": r["extracted_answer"], "tokens": toks[it["id"]], "output_tokens": r["output_tokens"]}
    return items, {"pairs_considered": considered, "items_selected": len(items), "source_run": str(cfg["source_run"])}


def main(cfg: dict, run) -> dict:
    """Run one condition on the selected items."""
    items, info = select_items(cfg)
    spec = resolve_condition(cfg)
    if spec["kind"] == "region_mask":
        frac = float(spec["from_frac"])
        for it in items:
            it["mask_from_step"] = int(math.floor(frac * it["ref"]["output_tokens"]))
            it["mask_from_frac"] = frac
    out = run_condition(cfg, run, items, score_item)
    out.update(info)
    if items and len(items) < int(cfg["n_items"]):
        out["note"] = f"only {len(items)} of {cfg['n_items']} pairs qualified"
    return out
