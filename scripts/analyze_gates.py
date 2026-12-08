#!/usr/bin/env python
"""Same as `./ck analyze`: a gate's verdict (G11, G12 or G13) from its finished condition runs.

    python scripts/analyze_gates.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml
    python scripts/analyze_gates.py experiments/E010-no-image-control/config.gate.yaml --runs runs/E010-.../<ts>-vd-full ... --no-write

Without --runs it uses the finished folders runs/<experiment>/<condition>/; --runs names folders explicitly
(for example the older timestamped ones of E010). Writes runs/<experiment>/analysis/ unless --no-write.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuekeep.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["analyze", *sys.argv[1:]])
