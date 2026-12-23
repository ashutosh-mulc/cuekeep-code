"""E011 (gate G12): counterfactual chart pairs under pruning. Each run is one condition and runs both images of
every pair. `./ck analyze E011` gives the verdict across conditions."""
from __future__ import annotations

import json
from pathlib import Path

from cuekeep.conditions.runner import run_condition
from cuekeep.data.chart_pairs import load_pairs, pair_items
from cuekeep.eval.scoring import score_item
from cuekeep.tracking import resolve_path


def pairs_path(cfg: dict) -> Path:
    return resolve_path(cfg["pairs_dir"])


def main(cfg: dict, run) -> dict:
    """Run one condition on both images of every pair."""
    pdir = pairs_path(cfg)
    pairs = load_pairs(str(pdir))[: cfg.get("n_pairs")]
    manifest = json.loads((pdir / "manifest.json").read_text())
    want = cfg.get("pairs_expected_sha256")
    if want and manifest["pixels_sha256"] != want:
        print(f"[E011] WARNING: pair pixels differ from the laptop build ({manifest['pixels_sha256']} vs {want}); "
              f"matplotlib {manifest['matplotlib']}, FreeType {manifest['freetype']}. Report this.")
    out = run_condition(cfg, run, pair_items(pairs, str(pdir)), score_item)
    out.update(n_pairs=len(pairs), pairs_sha256=manifest["pixels_sha256"],
               pairs_match_laptop=(manifest["pixels_sha256"] == want) if want else None)
    return out
