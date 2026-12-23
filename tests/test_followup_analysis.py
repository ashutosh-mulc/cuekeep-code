"""G22 (E021) and G23 (E022) analyses on synthetic runs with known answers."""
import json

import numpy as np
import pytest

from cuekeep.eval.followup_analysis import analyze_g22, analyze_g23

G22 = {"run": "sweep", "primary": "rvis_cos/1", "direction": {"rvis_cos": -1}, "window": 32, "early": [0.02, 0.05],
       "late": [0.5], "min_units": 20, "n_boot": 200}


def _sweep(tmp_path, early_drop, flip_early, flip_late, n=60, seed=0):
    """Masked traces drop the score by `early_drop` at early cutoffs and not at all at late ones. Unmasked traces never
    drop it."""
    rng = np.random.default_rng(seed)
    units, answers = [], []
    for lam in (0.02, 0.05, 0.5):
        for i in range(n):
            drop = early_drop if lam < 0.1 else 0.0
            a, b = 0.8 + rng.normal(0, 0.01), 0.8 + rng.normal(0, 0.01)
            sig = [0.8, a - drop, 0.8, b]                       # masked before/after, unmasked before/after
            units.append({"id": f"p{i}", "frac": lam, "windows": {"32": {"signals": {"rvis_cos/1": sig}}}})
            share = flip_early if lam < 0.1 else flip_late
            answers.append({"id": f"p{i}", "frac": lam, "changed": i < share * n})
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    return {"sweep": units}, {"sweep": tmp_path}


@pytest.mark.parametrize("drop,fe,fl,verdict", [(0.05, 0.6, 0.15, "follows"), (0.0, 0.6, 0.15, "flat"),
                                                (-0.05, 0.6, 0.15, "opposite"), (0.05, 0.2, 0.15, "no_gradient")])
def test_g22_verdicts(tmp_path, drop, fe, fl, verdict):
    runs, dirs = _sweep(tmp_path, drop, fe, fl, n=1500 if verdict == "flat" else 60)   # "flat" needs a small sampling error
    md, out = analyze_g22(runs, G22, dirs=dirs)
    assert out["gate/verdict"] == verdict and out["gate/pass"] == (verdict == "follows"), md
    assert out["gate/flip_gap"] == pytest.approx(fe - fl, abs=1 / 60)


def test_g22_incomplete_without_enough_units(tmp_path):
    runs, dirs = _sweep(tmp_path, 0.05, 0.6, 0.15, n=5)
    assert analyze_g22(runs, G22, dirs=dirs)[1]["gate/verdict"] == "incomplete"


G23 = {"by_frac": {0.0: "fv-f0", 0.5: "fv-f50"}, "img_by_frac": {0.0: "img-f0", 0.5: "img-f50"}, "rerun_fastv": "fastv33",
       "rerun_full": "full", "decide_frac": 0.5, "n_boot": 2000}


def _row(i, changed, ref="1"):
    return {"id": i, "extracted_answer": "2" if changed else ref, "ref_answer": ref, "hit_cap": False}


def _g23(tmp_path, fv50, img50, noise_fv=0.1, noise_full=0.1, n=100):
    ids = [f"p{i}" for i in range(n)]
    k = lambda s: [i < s * n for i in range(n)]                                          # noqa: E731
    base = tmp_path / "e013"
    for name, share in {"fastv33": noise_fv, "full": noise_full, "img-f0": 0.6, "img-f50": img50}.items():
        (base / name).mkdir(parents=True)
        (base / name / "results.jsonl").write_text("".join(json.dumps(_row(i, c)) + "\n" for i, c in zip(ids, k(share))))
    runs = {f"vd/{c}": [_row(i, x) for i, x in zip(ids, k(share))] for c, share in {"fv-f0": 0.6, "fv-f50": fv50}.items()}
    return analyze_g23(runs, {**G23, "baseline_runs": str(base)}, dirs=None)


@pytest.mark.parametrize("fv,img,verdict", [(0.5, 0.1, "recovery"), (0.1, 0.5, "opposite"), (0.15, 0.1, "unresolved")])
def test_g23_verdicts(tmp_path, fv, img, verdict):
    md, out = _g23(tmp_path, fv, img)
    assert out["gate/verdict"] == verdict, md
    assert out["gate/D_pts"] == pytest.approx(100 * ((fv - 0.1) - (img - 0.1)), abs=0.5)
    assert out["gate/n"] == 100 and out["gate/noise_fastv"] == 10.0
