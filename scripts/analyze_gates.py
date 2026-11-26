#!/usr/bin/env python
"""Compute a gate's verdict (G11, G12 or G13) from its condition runs, and record it as an analysis run.

    python scripts/analyze_gates.py experiments/E010-no-image-control/config.gate.yaml
    python scripts/analyze_gates.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml --runs runs/E011-.../<ts>-full ...

Uses the latest finished run of each condition under runs/<experiment>/ (or only the --runs given), the
thresholds in the config's `gate:` block, and cuekeep.eval.gate_analysis. Prints the markdown and writes
runs/<experiment>/<ts>-analysis/: analysis.md, runs_used.json, and summary.json with the gate/* values.
Record the decision on the laptop with scripts/gate.py, from those values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuekeep.eval.gate_analysis import ANALYZERS, find_runs, load_rows  # noqa: E402
from cuekeep.tracking import Run, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", nargs="+", default=None, help="run directories to use (default: latest per condition)")
    ap.add_argument("--no-write", action="store_true", help="print only; do not create an analysis run")
    args = ap.parse_args()
    cfg = load_config(args.config)
    g = cfg.get("gate") or {}
    gid = g.get("id")
    if gid not in ANALYZERS:
        sys.exit(f"config has gate.id {gid!r}; expected one of {sorted(ANALYZERS)}")
    exp = Path(args.config).resolve().parent.name
    runs_dir = ROOT / "runs" / exp
    if not runs_dir.exists() and not args.runs:
        sys.exit(f"no runs under {runs_dir}")
    found = find_runs(runs_dir, args.runs, model_id=(cfg.get("model") or {}).get("id"))
    if not found:
        sys.exit("no finished condition runs found")
    md, summary = ANALYZERS[gid]({k: load_rows(v) for k, v in found.items()}, g)
    used = {k: str(v.relative_to(ROOT) if v.is_absolute() and ROOT in v.parents else v) for k, v in found.items()}
    md = md + "\n\nRuns used:\n" + "\n".join(f"- {k}: {v}" for k, v in sorted(used.items())) + "\n"
    print(md)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("gate/")}, indent=2, default=str))
    if args.no_write:
        return
    with Run(exp, {**cfg, "analysis_of": used}, tag="analysis") as run:
        (run.dir / "analysis.md").write_text(md)
        (run.dir / "runs_used.json").write_text(json.dumps(used, indent=2))
        run.finish(summary)
        print(f"[analysis] wrote {run.dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
