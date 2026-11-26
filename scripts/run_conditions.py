#!/usr/bin/env python
"""Run several conditions of one experiment config, JOBS at a time, each in its own process and run directory.

    GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh <config.yaml> \
        --conditions full fastv33 dstp blank --jobs 4 --tag-prefix vd- --set dataset.version=vision_dominant

Each condition becomes `python scripts/run.py <config> condition=<c> <--set ...> --tag <prefix><c>`, so it
writes runs/<E###>/<ts>-<prefix><c>/ with the shared schema (cuekeep.conditions.runner). Logs go to
runs/<E###>/_launch/<stamp>-<prefix><c>.log. Without --conditions, the config's `run_conditions` list is used.
All jobs share the visible GPU(s) (CUDA_VISIBLE_DEVICES); each holds one copy of the model (~9 GB for 4B).
Exit status is non-zero if any condition failed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuekeep.tracking import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", 4)))
    ap.add_argument("--tag-prefix", default="")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    ap.add_argument("--override-gates", default=None, metavar="REASON")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    conds = args.conditions or cfg.get("run_conditions") or []
    unknown = [c for c in conds if c not in (cfg.get("conditions") or {})]
    if not conds or unknown:
        sys.exit(f"[conditions] nothing to run or unknown conditions {unknown}; defined: {sorted(cfg.get('conditions') or {})}")
    exp = Path(args.config).resolve().parent.name
    logdir = ROOT / "runs" / exp / "_launch"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    def one(c: str) -> tuple:
        tag = f"{args.tag_prefix}{c}"
        cmd = [sys.executable, str(ROOT / "scripts" / "run.py"), args.config, f"condition={c}", *args.set, "--tag", tag]
        if args.override_gates:
            cmd += ["--override-gates", args.override_gates]
        log = logdir / f"{stamp}-{tag}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"[conditions] {'ok' if rc == 0 else 'FAILED'} {tag} ({(time.time() - t0) / 60:.1f} min) log={log.relative_to(ROOT)}",
              flush=True)
        return tag, rc

    print(f"[conditions] {exp}: {len(conds)} conditions, {args.jobs} at a time: {conds}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(one, conds))
    failed = [t for t, rc in results if rc != 0]
    print(f"[conditions] done; failed: {failed or 'none'}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
