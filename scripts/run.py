#!/usr/bin/env python
"""Run a single-run experiment: resolve its config, open a new timestamped run directory, call `main(cfg, run)`.

    python scripts/run.py experiments/E001-pooled-attention-fidelity/config.synthetic.yaml [key=value ...] [--tag name]

Experiments with conditions (E010-E012) run through `./ck run` instead, which reuses and resumes fixed run
folders (runs/<E###>/<condition>/). This script is for the older single-run experiments (E000-E005).

The experiment ID is the config's parent folder name. The runner is `run.py` next to the config,
unless the config sets `runner:`. An experiment may have one config per tier (`config.gate.yaml`,
`config.main.yaml`). A config that sets `requires_gates: [G2, ...]` will not start until those gates
are passed in experiments/gates.yaml (see research/experiment_design.md).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuekeep.tracking import Run, load_config  # noqa: E402
from cuekeep.tracking.config import display_path  # noqa: E402
from cuekeep.tracking.gates import check_gates, load_gates  # noqa: E402
from cuekeep.tracking.run import resolve_device, seed_everything  # noqa: E402


def main() -> None:
    """Run one single run experiment after checking its gates."""
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    ap.add_argument("--tag", default=None, help="suffix for the run directory name (default: the config's tier)")
    ap.add_argument("--override-gates", default=None, metavar="REASON",
                    help="run although required gates have not passed; the reason is recorded in the run")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path, args.overrides)
    exp_dir = cfg_path.parent
    exp_id = exp_dir.name
    runner = exp_dir / cfg.get("runner", "run.py")
    if not runner.exists():
        sys.exit(f"[run] no runner at {runner}")

    blocking = check_gates(cfg.get("requires_gates"), load_gates())
    if blocking:
        msg = "\n  ".join(blocking)
        if not args.override_gates:
            sys.exit(f"[run] {exp_id} is held by gates that have not passed:\n  {msg}\n"
                     f"Run the gate first (research/experiment_design.md), or pass --override-gates REASON.")
        print(f"[run] WARNING: overriding gates ({args.override_gates}):\n  {msg}")
        cfg["gate_override"] = {"reason": args.override_gates, "blocking": blocking}

    cfg["device"] = resolve_device(cfg)
    seed_everything(cfg.get("seed", 0))

    spec = importlib.util.spec_from_file_location(f"{exp_id}_runner", runner)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with Run(exp_id, cfg, tag=args.tag or cfg.get("tier")) as run:
        print(f"[run] {exp_id} → {display_path(run.dir)}")
        summary = mod.main(cfg, run) or {}
        run.finish(summary)
        print(f"[run] done: {summary}")


if __name__ == "__main__":
    main()
