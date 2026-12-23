#!/usr/bin/env python
r"""Build the counterfactual chart pairs for gate G12 (and the key regions of G13).

    python scripts/make_pairs.py --out data/chart_pairs/synthetic-v1 --n 100 --seed 20261126
    python scripts/make_pairs.py --out data/chart_pairs/chartqa-v1 --source chartqa_tables \
        --tables-dir <ChartQA Dataset>/test/tables --n 100 --seed 20261126      # only once ChartQA is cleared

Writes <out>/images/*.png, pairs.jsonl and manifest.json, and checks every pair (only the pixels of the edited
mark differ and the gold answer flips). `--expect-sha` compares the manifest's pixel digest with the one recorded
on the laptop. A mismatch is a warning and not an error: a different FreeType build can move pixels, and the
checks on each pair still hold."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuekeep.data.chart_pairs import build_pairs, read_chartqa_tables, synthetic_tables  # noqa: E402


def main() -> None:
    """Build the chart pairs, or reuse them when they already exist."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--source", choices=["synthetic", "chartqa_tables"], default="synthetic")
    ap.add_argument("--tables-dir", default=None, help="ChartQA tables/ directory (source chartqa_tables)")
    ap.add_argument("--size", type=int, nargs=2, default=[800, 600], metavar=("W", "H"))
    ap.add_argument("--expect-sha", default=None, help="pixel digest recorded on the laptop (manifest pixels_sha256)")
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "pairs.jsonl").exists():
        # Never overwrite pairs that runs may already point at: reuse them (delete the folder to rebuild).
        print(f"{out}/pairs.jsonl exists; reusing it.")
        m = json.loads((out / "manifest.json").read_text())
    elif args.source == "synthetic":
        m = build_pairs(synthetic_tables(4 * args.n, args.seed), str(out), args.n, args.seed, size=tuple(args.size))
    else:
        if not args.tables_dir:
            sys.exit("--tables-dir is required for --source chartqa_tables")
        tables = read_chartqa_tables(args.tables_dir, 4 * args.n, args.seed)
        m = build_pairs(tables, str(out), args.n, args.seed, size=tuple(args.size))
    print(json.dumps(m, indent=2))
    if args.expect_sha and m["pixels_sha256"] != args.expect_sha:
        print(f"WARNING: pixel digest {m['pixels_sha256']} differs from the laptop's {args.expect_sha}. "
              f"Report it (matplotlib {m['matplotlib']}, FreeType {m['freetype']}); the pairs are still valid.")
    elif args.expect_sha:
        print("pixel digest matches the laptop build")


if __name__ == "__main__":
    main()
