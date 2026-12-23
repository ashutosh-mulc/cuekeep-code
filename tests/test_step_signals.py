"""G15 (E014): summaries of the signals at each step, DSTP's simulated trigger, AUROC with a bootstrap over
problems, and the gate rule at its boundaries. No model, takes seconds."""
import importlib.util
import json
import random

import numpy as np
import pytest

from cuekeep.eval.step_signals import (auroc, cluster_bootstrap, dstp_triggers, profile, signals_of, trace_summary,
                                       window_mean, window_stats)
from cuekeep.tracking import REPO_ROOT


# ----------------------------------------------------------------------------- the simulated trigger

def test_dstp_triggers_follow_the_policy_schedule():
    # Detection runs from step 1. A trigger opens L steps (itself included) without detection, which resumes at
    # s + L + 1.
    assert dstp_triggers([1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], tau=0.75, window=2) == [1, 4]
    assert dstp_triggers([0.1] * 10, tau=0.75, window=3) == [1, 5, 9]          # step 0 (the anchor) never fires
    assert dstp_triggers([1.0, 0.9, 0.8], tau=0.75, window=20) == []
    assert dstp_triggers([1.0, 0.75, 0.7499], tau=0.75, window=20) == [2]      # strictly below tau


def test_dstp_triggers_match_the_dstp_policy_on_its_own_scores():
    """Drive masking.DSTP with random query directions. Its recorded scores, laid out step by step (with window steps
    filled with values that would fire if detection ran there), must give back exactly its triggers."""
    torch = pytest.importorskip("torch")
    from test_conditions import _dstp_setup as dstp_setup, _step as step     # orthogonal visual keys (no model)
    for seed in range(20):
        rng = random.Random(seed)
        window = rng.choice([1, 2, 3, 5])
        pol, k, P, _ = dstp_setup(tau=0.9, window=window)
        n = 40
        for s in range(1, n):
            w = {j: rng.uniform(0.0, 4.0) for j in range(6)}
            step(pol, k, P, w, s)
        series = [1.0] + [0.0] * (n - 1)                       # 0.0: below tau wherever detection did not run
        for s, v in pol.scores:
            series[s] = v
        assert dstp_triggers(series, tau=0.9, window=window) == pol.triggers, seed
        assert torch.is_tensor(pol.keep)


# ----------------------------------------------------------------------------- windows and profiles

def test_window_mean_profile_and_window_stats():
    x = np.arange(10, dtype=float)
    assert window_mean(x, 2, 5) == pytest.approx(3.0)
    assert window_mean(x, -1, 3) is None and window_mean(x, 8, 11) is None and window_mean(x, 4, 4) is None
    assert profile(x, t=4, span=4, bin_=2) == [0.5, 2.5, 4.5, 6.5]
    assert profile(x, t=2, span=4, bin_=2) == [None, 0.5, 2.5, 4.5]          # bins outside the trace are None
    sig = {"rvis_cos/1": np.array([1, .9, .9, .5, .9, .5, .5, .9, .9, .9]), "entropy": x}
    st = window_stats(sig, T=10, t=4, w=3, tau=0.75, window=1, rvis=["rvis_cos/1"], span=2, bin_=2)
    r = st["rvis_cos/1"]
    # triggers with L = 1: step 3 (0.5), then detection resumes at 5 (0.5), so [3, 5]. Step 6 is skipped
    assert r["trig_before"] == 1 and r["trig_after"] == 1
    assert r["before"] == pytest.approx((.9 + .9 + .5) / 3) and r["after"] == pytest.approx((.9 + .5 + .5) / 3)
    assert r["below_before"] == pytest.approx(1 / 3) and r["below_after"] == pytest.approx(2 / 3)
    assert st["entropy"]["before"] == pytest.approx(2.0) and "trig_after" not in st["entropy"]
    st = window_stats(sig, T=6, t=4, w=3, tau=0.75, window=1, rvis=["rvis_cos/1"], span=2, bin_=2)
    assert st["entropy"]["after"] is None                                     # T cuts the trace: window does not fit


def test_signals_of_and_trace_summary():
    rec = {"id": "a", "rvis_cos": {"1": [1, .5, .9, .9]}, "key_mass": {"1": [.1, .2, .3, .4]}, "entropy": [2, 2, 2, 2]}
    sig = signals_of(rec, ["rvis_cos/1", "rvis_cos/18", "key_mass/1", "entropy"])
    assert sorted(sig) == ["entropy", "key_mass/1", "rvis_cos/1"]             # layer 18 not logged: left out
    ts = trace_summary(sig, T=4, tau=0.75, window=20, rvis=["rvis_cos/1", "rvis_cos/18"], split=2)
    assert ts["levels"]["key_mass/1"] == pytest.approx(0.3)                   # steps 1..3
    assert ts["levels_before_mask"]["key_mass/1"] == pytest.approx(0.2)
    assert ts["levels_after_mask"]["key_mass/1"] == pytest.approx(0.35)
    d = ts["dstp"]["rvis_cos/1"]
    assert d["triggers"] == 1 and d["first_trigger"] == 1 and d["per_1000"] == pytest.approx(1000 / 3)
    assert d["below_tau_share"] == pytest.approx(1 / 3) and "rvis_cos/18" not in ts["dstp"]


# ----------------------------------------------------------------------------- AUROC and the bootstrap

def test_auroc_ties_and_known_values():
    assert auroc([2, 3], [0, 1]) == 1.0 and auroc([0, 1], [2, 3]) == 0.0
    assert auroc([1, 1], [1, 1]) == 0.5
    assert auroc([1, 2], [1, 0]) == pytest.approx((0.5 + 1 + 1 + 1) / 4)
    assert auroc([], [1]) != auroc([], [1])                                   # NaN
    rng = np.random.default_rng(0)
    for _ in range(20):                                                       # against the O(n²) definition
        a, b = rng.integers(0, 5, 30).astype(float), rng.integers(0, 5, 25).astype(float)
        brute = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
        assert auroc(a, b) == pytest.approx(brute)


def test_cluster_bootstrap_resamples_whole_problems():
    # Two problems with two units each, and the statistic is the mean of x. Resampling problems can only give the
    # means 1.0 (both draws are problem a), 3.0 (both b) or 2.0 (one of each).
    x = np.array([1.0, 1.0, 3.0, 3.0])
    seen = set()
    lo, hi = cluster_bootstrap(["a", "a", "b", "b"], lambda ix: seen.add(float(x[ix].mean())) or float(x[ix].mean()),
                               n_boot=300, seed=0)
    assert seen <= {1.0, 2.0, 3.0} and lo == 1.0 and hi == 3.0
    assert cluster_bootstrap(["a", "b"], lambda ix: float(x[ix].mean()), 50, 1) == \
        cluster_bootstrap(["a", "b"], lambda ix: float(x[ix].mean()), 50, 1)       # seeded


# ----------------------------------------------------------------------------- the G15 rule

G15 = {"primary": "rvis_cos/1", "direction": {"rvis_cos": -1, "key_mass": 1, "entropy": 1},
       "reacts_auroc_min": 0.70, "opposite_auroc_max": 0.30, "no_reaction_band": 0.10, "min_units": 60,
       "n_boot": 300, "seed": 0}


def _units(n, masked_drop, null_drop, n_problems=None):
    """n units. After t the RVIS score falls by masked_drop[i] in the masked trace and by null_drop[i] in the unmasked
    one."""
    rows = []
    for i in range(n):
        def side(drop):
            return {"before": 0.9, "after": 0.9 - drop, "profile": [0.9, 0.9 - drop], "trig_before": 0,
                    "trig_after": int(drop > 0.1), "below_before": 0.0, "below_after": 0.0}
        rows.append({"unit": f"p{i}@0.5", "id": f"p{i % (n_problems or n)}", "frac": 0.5, "t": 200, "eligible": True,
                     "why": None, "window": 128, "tau": 0.75, "dstp_window": 20, "profile_span": 128,
                     "profile_bin": 128, "null_condition": "full", "think_close_known": False,
                     "signals": {"rvis_cos/1": {"mask": side(masked_drop[i]), "null": side(null_drop[i])}}})
    return rows


def _with_auroc(target, n=100):
    """Masked responses k/n, ... arranged so that the AUROC against a fixed null set is exactly `target` (n = 100)."""
    null = [0.0] * n
    k = round(target * n)                       # k units above every null value, the rest below
    masked = [0.2] * k + [-0.2] * (n - k)
    return _units(n, masked, null)


@pytest.mark.parametrize("target,verdict", [(0.75, "reacts"), (0.70, "reacts"), (0.69, "weak"), (0.60, "weak"),
                                            (0.59, "no_reaction"), (0.50, "no_reaction"), (0.41, "no_reaction"),
                                            (0.40, "weak"), (0.31, "weak"), (0.30, "reacts_opposite"),
                                            (0.10, "reacts_opposite")])
def test_g15_rule_boundaries(target, verdict):
    from cuekeep.eval.gate_analysis import analyze_g15
    md, s = analyze_g15({"summary": _with_auroc(target)}, G15)
    assert s["gate/primary_auroc"] == pytest.approx(target)
    assert s["gate/verdict"] == verdict and s["gate/pass"] is (verdict == "reacts")


def test_g15_needs_the_ci_too_and_enough_units():
    from cuekeep.eval.gate_analysis import analyze_g15, g15_verdict
    assert g15_verdict(0.8, -0.01, 0.2, G15) == "weak"                       # AUROC high, CI reaches 0
    assert g15_verdict(0.2, -0.2, 0.01, G15) == "weak"
    s = analyze_g15({"summary": _with_auroc(0.9, n=59)}, G15)[1]
    assert s["gate/verdict"] == "incomplete" and s["gate/pass"] is False
    rows = _with_auroc(0.9) + [{"unit": "x@0.5", "id": "x", "eligible": False, "why": "mask_never_fired"}]
    s = analyze_g15({"summary": rows}, G15)[1]
    assert s["gate/units_not_used"] == {"mask_never_fired": 1} and s["gate/n_units"] == 100


def test_g15_secondary_and_problem_clusters():
    from cuekeep.eval.gate_analysis import analyze_g15
    rows = _units(80, [0.3] * 40 + [0.0] * 40, [0.0] * 80, n_problems=20)    # 4 units per problem
    md, s = analyze_g15({"summary": rows}, G15)
    assert s["gate/n_problems"] == 20 and s["secondary/hit_rate"] == pytest.approx(0.5)
    assert s["secondary/false_alarm_rate"] == 0.0 and "Secondary" in md


# ----------------------------------------------------------------------------- the E014 runner refuses clearly

def test_e014_refuses_when_the_step_logs_are_missing(tmp_path):
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "e014_run", REPO_ROOT / "experiments" / "E014-dstp-detector-under-image-removal" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = tmp_path / "E013-x" / "full"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"status": "ok"}))
    (d / "results.jsonl").write_text(json.dumps({"id": "a", "output_tokens": 5, "hit_cap": False}) + "\n")
    with pytest.raises(FileNotFoundError, match="steps.jsonl.gz is missing.*where E013 ran"):
        mod.Condition(tmp_path / "E013-x", "full", ["rvis_cos/1"], None)
