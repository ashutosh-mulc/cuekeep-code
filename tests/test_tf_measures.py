"""E015 / G16: per-pass summaries, ratio statistics, verdict boundaries and the analyzer on synthetic rows."""
import math

import numpy as np
import pytest

from cuekeep.eval.tf_measures import band_verdict, binned, ratio_of_sums, repair, summarise_pass, time_verdict


def test_summarise_pass_segments_answer_and_local():
    T, think_end = 1500, 1400
    kl = np.zeros(T)
    kl[:64] = 1.0
    kl[64:256] = 2.0
    kl[256:1024] = 3.0
    kl[1024:think_end] = 4.0
    kl[think_end + 1:] = 5.0
    dlp = np.zeros(T)
    dlp[think_end + 1:] = -0.5
    s = summarise_pass(kl, dlp, think_end, finished=True, t=1000, local=50)
    assert s["kl_seg"] == {"0-64": 1.0, "64-256": 2.0, "256-1024": 3.0, "1024-end": 4.0}
    assert s["kl_ans"] == 5.0 and s["n_ans"] == T - think_end - 1
    assert s["dlogp_ans"] == pytest.approx(-0.5 * (T - think_end - 1))
    assert s["kl_local"] == pytest.approx((24 * 3 + 26 * 4) / 50)
    assert s["kl_think_after"] == pytest.approx((24 * 3 + 376 * 4) / 400)
    assert s["kl_after"] == pytest.approx(float(kl[1000:].mean()), rel=1e-4)


def test_summarise_pass_without_an_answer():
    kl, dlp = np.ones(300), np.zeros(300)
    capped = summarise_pass(kl, dlp, think_end=None, finished=False, t=100)
    assert capped["kl_ans"] is None and capped["dlogp_ans"] is None and capped["n_ans"] == 0
    assert capped["kl_seg"] == {"0-64": 1.0, "64-256": 1.0, "256-1024": 1.0}      # fixed names, cut at T
    kl2 = np.arange(256, dtype=float)
    s = summarise_pass(kl2, np.zeros(256), think_end=256, finished=False)
    assert set(s["kl_seg"]) == {"0-64", "64-256"} and s["kl_seg"]["64-256"] == float(kl2[64:256].mean())
    closed_but_cut = summarise_pass(kl, dlp, think_end=250, finished=False)
    assert closed_but_cut["kl_ans"] is None                                     # the answer was cut by the cap
    short = summarise_pass(kl[:40], dlp[:40], think_end=30, finished=True, t=35, local=128)
    assert short["kl_seg"] == {"0-64": 1.0} and short["kl_local"] == 1.0 and short["n_ans"] == 9
    with pytest.raises(ValueError):
        summarise_pass(kl, dlp[:10], None, False)


def test_binned_and_ratios():
    assert binned([1, 1, 2, 2, 3], 2) == [1.0, 2.0, 3.0]
    num, den = np.array([1.0, 3.0]), np.array([2.0, 2.0])
    assert ratio_of_sums(num, den) == 1.0
    assert ratio_of_sums(num, den, np.array([0, 0])) == 0.5                    # bootstrap indices may repeat
    assert math.isnan(ratio_of_sums(num, np.zeros(2)))
    assert repair(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == 0.5
    assert repair(np.array([3.0]), np.array([2.0])) == -0.5


@pytest.mark.parametrize("r,verdict", [
    ({0: 1.0, 16: 0.5, 64: 0.08, 1024: 0.01}, "early"),
    ({0: 1.0, 256: 0.10}, "early"),                     # at the threshold, at the boundary step
    ({0: 1.0, 256: 0.11, 512: 0.09}, "gradual"),
    ({0: 1.0, 1024: 0.10}, "gradual"),
    ({0: 1.0, 1024: 0.11}, "late"),
    ({0: 1.0, 2048: 0.0}, "late"),                      # steps past gradual_by do not count
    ({}, "incomplete"),
    ({4096: 0.0}, "incomplete"),
])
def test_time_verdict(r, verdict):
    assert time_verdict(r, 256, 1024, 0.10) == verdict


@pytest.mark.parametrize("d,ci,verdict", [
    (0.05, (0.01, 0.09), "above"), (0.20, (-0.01, 0.4), "unclear"), (0.049, (-0.1, 0.2), "same"),
    (-0.049, (-0.2, 0.1), "same"), (-0.05, (-0.09, -0.01), "below"), (-0.3, (-0.5, 0.01), "unclear"),
    (float("nan"), (0, 0), "incomplete")])
def test_band_verdict(d, ci, verdict):
    assert band_verdict(d, ci, 0.05) == verdict


def test_layer_sets_on_both_models():
    from cuekeep.analysis.teacher_forced import layer_set
    sets = {"all": [0, 1], "low": [0, 0.3333], "mid": [0.3333, 0.6667], "high": [0.6667, 1],
            "top-half": [0.5, 1], "top-sixth": [0.8333, 1]}
    got = {k: layer_set(v, 36) for k, v in sets.items()}
    assert got["all"] == tuple(range(36)) and got["low"] == tuple(range(12)) and got["mid"] == tuple(range(12, 24))
    assert got["high"] == tuple(range(24, 36)) and got["top-half"] == tuple(range(18, 36))
    assert got["top-sixth"] == tuple(range(30, 36))
    assert layer_set(sets["mid"], 4) == (1, 2) and layer_set(sets["top-sixth"], 4) == (3,)
    for bad in ([0.5, 0.5], [-0.1, 1], [0.2, 1.1], [0.0, 0.01]):
        with pytest.raises(ValueError):
            layer_set(bad, 36)


def test_random_windows_are_spaced_and_cover_the_trace():
    torch = pytest.importorskip("torch")
    from cuekeep.conditions.masking import random_windows
    starts = []
    for seed in range(400):
        s = random_windows(3, 100, 20, torch.Generator().manual_seed(seed))
        assert len(s) == 3 and all(b - a >= 21 for a, b in zip(s, s[1:])) and 1 <= s[0] and s[-1] < 100
        starts += s
    assert min(starts) == 1 and max(starts) == 99                             # both ends are reachable
    assert random_windows(10, 50, 20, torch.Generator().manual_seed(0)) == \
        random_windows(10, 50, 20, torch.Generator().manual_seed(0))          # seeded
    assert len(random_windows(10, 50, 20, torch.Generator())) == 3             # (49 + 20) // 21
    assert random_windows(0, 50, 20, torch.Generator()) == [] and random_windows(5, 1, 20, torch.Generator()) == []


# ----------------------------------------------------------------------------- the G16 analyzer

G = {"id": "G16", "map": "map", "dstp": "dstp", "times": [0, 16, 64, 256, 1024],
     "layer_sets": ["all", "low", "mid", "high", "top-half", "top-sixth"], "top_sets": ["top-half", "high", "top-sixth"],
     "bands": ["low", "mid", "high"], "schedule": [256], "split": 256, "min_problems": 60, "n_boot": 300, "seed": 0,
     "floor_max": 0.02, "negligible_ratio": 0.10, "early_by": 256, "gradual_by": 1024, "margin": 0.05,
     "min_repair": 0.05, "early_share": 0.80, "schedule_for_pass": 256}


def _map_row(i, ratio_at, set_ratio, null=0.001, rng=None, end=1899):
    """A synthetic row of the map. The reference (image hidden from step 0, all layers) has mean KL `base` on every
    thinking span, and the cell (t, set) keeps ratio_at[t] x set_ratio[set] of it on its own steps [t, end)."""
    base = 1.0 + (rng.random() if rng is not None else 0.0)
    starts = [t for t in G["times"] if t < end]
    passes = [{"pass": "unmasked-again", "t": 0, "kl_all": 0.0, "kl_ans": 0.0},
              {"pass": "null", "t": 0, "kl_all": null, "kl_ans": null, "kl_from": {str(t): null * base for t in starts}}]
    for t in G["times"] + ["answer"]:
        tt = end + 1 if t == "answer" else t
        for ls in G["layer_sets"]:
            r = ratio_at.get(t, 0.0) * (1.0 if ls == "all" else set_ratio.get(ls, 1.0))
            p = {"pass": f"img@{t}/{ls}", "t": tt, "kl_all": r, "kl_ans": 0.01 * r * base,
                 "kl_think_after": r * base if tt < end else None}
            if t == 0:
                p["kl_from"] = {str(u): base * (1.0 if ls == "all" else set_ratio.get(ls, 1.0)) for u in starts}
            passes.append(p)
    return {"id": f"p{i}", "eligible": True, "finished": True, "think_end": end, "T": end + 101,
            "argmax_agreement": 1.0, "passes": passes}


def _dstp_row(i, kl, rng):
    noise = 1.0 + 0.05 * rng.standard_normal()
    passes = []
    for name, v in kl.items():
        p = {"pass": name, "t": 0, "kl_all": v * noise, "kl_ans": v * noise, "vis": 0.4,
             "kl_seg": {"0-64": v, "64-256": v, "256-1024": v, "1024-end": v}}
        passes.append(p)
    return {"id": f"p{i}", "eligible": True, "passes": passes}


DSTP_GOOD = {"fastv33": 1.0, "dstp": 0.5, "dstp-early": 0.55, "dstp-late": 0.95, "dstp-random0": 0.8,
             "dstp-random1": 0.8, "fastv-matched": 0.52, "sched256": 0.49}


def _analyze(map_rows, dstp_rows, **g):
    from cuekeep.eval.gate_analysis import ANALYZERS
    return ANALYZERS["G16"]({"map": map_rows, "dstp": dstp_rows}, {**G, **g})


def test_g16_early_need_informative_trigger_and_matching_schedule_pass():
    rng = np.random.default_rng(0)
    ratios = {0: 1.0, 16: 0.6, 64: 0.3, 256: 0.08, 1024: 0.02, "answer": 0.01}
    m = [_map_row(i, ratios, {"low": 0.3, "mid": 0.7, "high": 0.2, "top-half": 0.4, "top-sixth": 0.05}, rng=rng)
         for i in range(70)]
    d = [_dstp_row(i, DSTP_GOOD, rng) for i in range(70)]
    md, s = _analyze(m, d)
    assert s["gate/time_verdict"] == "early"
    assert s["gate/think_ratio"]["16"]["all"]["ratio"] == pytest.approx(0.6)
    assert s["gate/first_t_at_loose_ratio"] == 256 and s["gate/flag_floor"] is False
    assert s["gate/layers_givable_from_0"] == "top-sixth"                     # top-half 0.4, high 0.2, top-sixth 0.05
    assert s["gate/reading_band"] == "mid"
    assert s["gate/repair"]["dstp"]["repair"] == pytest.approx(0.5, abs=0.02)
    assert s["gate/timing_verdict"] == "informative"                          # 0.5 vs 0.2
    assert s["gate/budget_verdict"] == "budget"                               # 0.5 vs 0.48
    assert s["gate/early_late_verdict"] == "early"                            # 0.45 / 0.5 = 0.9
    assert s["gate/schedule_matches"] is True and s["gate/flag_floor"] is False
    assert s["gate/pass"] is True and "gate/pass: True" in md


def test_g16_a_layer_set_with_no_effect_at_all_counts_as_givable():
    rng = np.random.default_rng(4)
    m = [_map_row(i, {0: 1.0, 16: 0.05}, {"top-half": 0.0}, rng=rng) for i in range(70)]
    _, s = _analyze(m, [_dstp_row(i, DSTP_GOOD, rng) for i in range(70)])
    assert s["gate/think_ratio"]["0"]["top-half"]["ratio"] == 0.0 and s["gate/layers_givable_from_0"] == "top-half"


def test_g16_late_need_fails_and_no_repair_is_not_read():
    rng = np.random.default_rng(1)
    ratios = {0: 1.0, 16: 0.9, 64: 0.8, 256: 0.5, 1024: 0.3, "answer": 0.2}
    m = [_map_row(i, ratios, {}, rng=rng) for i in range(70)]
    flat = {k: 1.0 for k in DSTP_GOOD}
    flat["dstp"] = 0.98
    d = [_dstp_row(i, flat, rng) for i in range(70)]
    _, s = _analyze(m, d)
    assert s["gate/time_verdict"] == "late" and s["gate/layers_givable_from_0"] is None
    assert s["gate/timing_verdict"] == "no_repair" and s["gate/early_late_verdict"] == "no_repair"
    assert s["gate/pass"] is False


def test_g16_floor_and_sample_size_guards():
    """A round off floor can only raise the ratios, so it is flagged without blocking. Too few traces give
    "incomplete"."""
    rng = np.random.default_rng(2)
    ratios = {0: 1.0, 16: 0.08, "answer": 0.0}
    m = [_map_row(i, ratios, {}, null=0.05, rng=rng) for i in range(70)]       # null pass at 5 % of the effect
    d = [_dstp_row(i, DSTP_GOOD, rng) for i in range(70)]
    _, s = _analyze(m, d)
    assert s["gate/flag_floor"] is True and s["gate/floor_ratio"]["16"] == pytest.approx(0.05)
    assert s["gate/time_verdict"] == "early" and s["gate/pass"] is True
    _, s = _analyze(m[:10], d[:10])
    assert s["gate/time_verdict"] == "incomplete" and s["gate/timing_verdict"] == "incomplete"
    assert s["gate/pass"] is False


def test_g16_cells_past_the_end_of_thinking_are_not_used():
    """A grid step after </think> has no thinking steps left: such cells drop out of that step's ratio."""
    rng = np.random.default_rng(3)
    m = [_map_row(i, {0: 1.0, 16: 0.9, 64: 0.8, 256: 0.6, 1024: 0.5}, {}, rng=rng, end=500 if i < 30 else 1899)
         for i in range(70)]
    _, s = _analyze(m, [_dstp_row(i, DSTP_GOOD, rng) for i in range(70)])
    assert s["gate/think_ratio"]["1024"]["all"]["n"] == 40 and s["gate/think_ratio"]["1024"]["all"]["ratio"] == 0.5
    assert s["gate/think_ratio"]["0"]["all"]["ratio"] == 1.0 and s["gate/time_verdict"] == "late"


def test_g16_answer_readout_is_secondary():
    """The answer barely moves under teacher forcing (it restates the reasoning), so its ratios are reported only."""
    rng = np.random.default_rng(5)
    m = [_map_row(i, {0: 1.0, 16: 0.5, 64: 0.05}, {}, rng=rng) for i in range(70)]
    md, s = _analyze(m, [_dstp_row(i, DSTP_GOOD, rng) for i in range(70)])
    assert s["gate/time_verdict"] == "early" and s["gate/answer_ratio"]["16"]["all"]["ratio"] == pytest.approx(0.5)
    assert s["gate/n_map_answer"] == 70 and "Secondary, the answer" in md
