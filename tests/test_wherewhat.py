"""The "where vs what" gates (E016 to E020): scorers, selection of the kept set, loaders and the analyses of G17 to
G21."""
import json
import random

import pytest

torch = pytest.importorskip("torch")

from cuekeep.conditions.masking import KeepSet, divprune_keep, keep_count, random_keep  # noqa: E402
from cuekeep.conditions.runner import box_coverage, downsample_grid, item_seed  # noqa: E402
from cuekeep.eval import wherewhat_analysis as wa  # noqa: E402
from cuekeep.eval.wherewhat_scoring import (answer_text, box_iou, parse_box, parse_count, relaxed_correct,  # noqa: E402
                                            score_chartqa, score_countbench, score_refcoco, score_textvqa,
                                            score_wherewhat, short_answer, vqa_accuracy, vqa_normalize)


# ----------------------------------------------------------------------------- scorers

def test_answer_text_thinking_needs_a_closed_trace_and_instruct_uses_the_whole_output():
    assert answer_text("<think>a</think> 7") == "7"
    assert answer_text("still thinking about it") is None
    assert answer_text("7 apples", whole=True) == "7 apples"
    assert answer_text("x</think>\n3", whole=True) == "3"


@pytest.mark.parametrize("text,box", [
    ('```json\n[{"bbox_2d": [12, 30, 400, 500], "label": "dog"}]\n```', [12, 30, 400, 500]),
    ('{"bbox_2d":[400,500,12,30]}', [12, 30, 400, 500]),              # reversed corners are ordered
    ("The box is [100.5, 2, 300, 40].", [100.5, 2, 300, 40]),
    ("(100, 200), (300, 400)", [100, 200, 300, 400]),
    ("no coordinates here", None),
])
def test_parse_box(text, box):
    assert parse_box(text) == box


def test_refcoco_scales_0_1000_coordinates_to_pixels():
    W, H = 640, 480
    gt = [64.0, 48.0, 320.0, 240.0]                       # = [100, 100, 500, 500] on the scale of 0 to 1000
    s = score_refcoco('[{"bbox_2d": [100, 100, 500, 500]}]', gt, (W, H))
    assert s["parsed"] and s["correct"] and s["iou"] == pytest.approx(1.0) and s["box_out_of_range"] is False
    s = score_refcoco('[{"bbox_2d": [64, 48, 320, 240]}]', gt, (W, H))      # absolute pixels by mistake
    assert not s["correct"]
    assert score_refcoco(None, gt, (W, H))["parsed"] is False
    assert box_iou([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1 / 7)


def test_vqa_normalisation_and_leave_one_out_accuracy():
    assert vqa_normalize("Two dogs.") == "2 dogs"
    assert vqa_normalize("the Cat") == "cat"
    assert vqa_normalize("dont") == "don't"
    assert vqa_normalize("1,000") == "1000"
    assert vqa_accuracy("yes", ["yes"] * 3 + ["no"] * 7) == pytest.approx((3 * (2 / 3) + 7 * 1.0) / 10)
    assert vqa_accuracy("yes", ["yes"] * 2 + ["no"] * 8) == pytest.approx(0.6)
    assert vqa_accuracy("yes", ["yes"] * 10) == 1.0
    assert vqa_accuracy("maybe", ["yes"] * 10) == 0.0
    s = score_textvqa("The sign reads **STOP**.", ["stop"] * 10)
    assert s["score"] == 0.0                                # a sentence is not the short answer
    s = score_textvqa("**STOP**", ["stop"] * 10)
    assert s["score"] == 1.0 and s["correct"]


def test_short_answer():
    assert short_answer("blah\nThe answer is: 42%") == "42%"
    assert short_answer("x \\boxed{7} y") == "7"
    assert short_answer("Final answer: **Nike**.") == "Nike"
    assert short_answer("line one\n\nlast line.") == "last line"


def test_relaxed_accuracy_follows_pix2struct():
    assert relaxed_correct("12.5", "12.4") and not relaxed_correct("12.5", "13.5")
    assert relaxed_correct("0.5", "50%")
    assert relaxed_correct("0", "0") and not relaxed_correct("0", "0.01")   # a zero reference: exact string match
    assert relaxed_correct("Yes", "yes")
    assert score_chartqa("About $12.6 million", "12.5")["correct"]          # the only number is tried
    assert not score_chartqa("between 3 and 12.5", "12.5")["correct"]       # two numbers: no guess
    assert score_chartqa(None, "1")["parsed"] is False


def test_counts():
    assert parse_count("There are **five** circles.") == 5
    assert parse_count("3 cats and 4 dogs, so 7") == 7
    assert parse_count("none that I can see") is None
    assert score_countbench("\\boxed{10}", 10)["correct"]
    assert not score_countbench("9", 10)["correct"]


def test_dispatch_on_the_item_dataset():
    item = {"row_extra": {"dataset": "countbench"}, "answer": 4, "answer_whole": False}
    assert score_wherewhat(item, "<think>...</think>4")["correct"]
    assert not score_wherewhat(item, "4 (never closed)")["parsed"]
    assert score_wherewhat({**item, "answer_whole": True}, "4")["correct"]


# ----------------------------------------------------------------------------- kept sets

def test_random_keep_is_fixed_by_the_item_and_has_fastv_s_count():
    n = 307
    k = keep_count(n, 0.25)
    assert k == round(0.25 * n)
    a, b = random_keep(n, k, item_seed("refcoco-1")), random_keep(n, k, item_seed("refcoco-1"))
    assert torch.equal(a, b) and int(a.sum()) == k
    assert not torch.equal(a, random_keep(n, k, item_seed("refcoco-2")))
    assert item_seed("x") == item_seed("x") and 0 <= item_seed("x") < 2 ** 31


def _greedy_maxmin_reference(x, m):
    """A greedy max-min in plain Python under 1 - cos, to check divprune_keep against."""
    import math
    n = len(x)

    def d(i, j):
        dot = sum(a * b for a, b in zip(x[i], x[j]))
        return 1 - dot / (math.sqrt(sum(a * a for a in x[i])) * math.sqrt(sum(b * b for b in x[j])))
    first = max(range(n), key=lambda i: min(d(i, j) for j in range(n) if j != i))
    S = [first]
    while len(S) < m:
        S.append(max((i for i in range(n) if i not in S), key=lambda i: min(d(i, j) for j in S)))
    return sorted(S)


@pytest.mark.parametrize("seed", range(6))
def test_divprune_matches_a_plain_greedy_max_min(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(40, 8, generator=g, dtype=torch.float64)
    keep = divprune_keep(x, 10)
    assert int(keep.sum()) == 10
    assert torch.nonzero(keep).flatten().tolist() == _greedy_maxmin_reference(x.tolist(), 10)


def test_divprune_spreads_over_clusters():
    g = torch.Generator().manual_seed(0)
    centres = torch.eye(4, 16, dtype=torch.float64) * 10
    x = torch.cat([c + 0.01 * torch.randn(10, 16, generator=g, dtype=torch.float64) for c in centres])
    keep = divprune_keep(x, 4)
    assert sorted({int(i) // 10 for i in torch.nonzero(keep).flatten()}) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        divprune_keep(x, 0)


def test_keep_set_masks_like_fastv_from_layer_k():
    vis, P = (5, 25), 40
    keep = torch.zeros(20, dtype=torch.bool)
    keep[[0, 3, 7, 19, 11]] = True
    pol = KeepSet(vis, P, keep, k_layer=2)
    assert pol.hidden(1, 0, P, P, "cpu") is None
    row_from, hid, first = pol.hidden(2, 0, P, P, "cpu")
    assert row_from == 0 and first == 6
    assert hid[5:25].tolist() == (~keep).tolist() and not hid[:5].any() and not hid[25:].any()
    assert pol.visible_fraction(0) == 0.25
    assert pol.hidden(0, 0, P, P, "cpu") is None
    assert KeepSet(vis, P, keep, k_layer=0).hidden(0, 0, P, P, "cpu") is not None
    with pytest.raises(ValueError):
        KeepSet(vis, P, torch.zeros(20, dtype=torch.bool))


@pytest.mark.parametrize("gh,gw", [(13, 20), (15, 20), (24, 32), (8, 8), (7, 9), (1, 3), (31, 17)])
def test_downsample_grid_is_close_to_a_quarter(gh, gw):
    h, w = downsample_grid(gh, gw, 0.25)
    assert h >= 1 and w >= 1
    best = min(abs(a * b - 0.25 * gh * gw) for a in range(1, gh + 1) for b in range(1, gw + 1)
               if abs(a - gh / 2) <= 1 and abs(b - gw / 2) <= 1)
    assert abs(h * w - 0.25 * gh * gw) == pytest.approx(best)


def test_box_coverage_splits_interior_and_border_ring():
    gw = 6
    keep = torch.zeros(5 * gw, dtype=torch.bool)
    rect = (1, 5, 1, 5)                                  # rows 1 to 4 and cols 1 to 4: 16 cells, with a 2 x 2 interior
    for r, c in [(2, 2), (2, 3), (3, 2), (3, 3), (1, 1)]:
        keep[r * gw + c] = True
    cov = box_coverage(keep, rect, gw)
    assert cov["box_cells"] == 16 and cov["interior_cells"] == 4
    assert cov["cover_interior"] == 1.0 and cov["cover_border"] == pytest.approx(1 / 12, abs=5e-5)   # stored to 4 decimals
    assert cov["cover_outside"] == 0.0
    small = box_coverage(keep, (1, 3, 1, 3), gw)          # a 2 x 2 box has no interior
    assert small["cover_interior"] is None and small["interior_cells"] == 0


# ----------------------------------------------------------------------------- loaders and condition setup

def test_loader_samples_are_nested_and_chartqa_keeps_the_human_split(tmp_path):
    pytest.importorskip("datasets")
    from cuekeep.data.wherewhat import load_wherewhat, sample_indices
    from cuekeep.testing.fake_wherewhat import build
    build(tmp_path, n=6)
    a = load_wherewhat("refcoco", {"from_disk": tmp_path / "refcoco", "n": 2})
    b = load_wherewhat("refcoco", {"from_disk": tmp_path / "refcoco", "n": 4})
    assert [x["id"] for x in a] == [x["id"] for x in b[:2]]
    it = b[0]
    x0, y0, x1, y1 = it["answer"]
    assert x1 - x0 == pytest.approx(40) and y1 - y0 == pytest.approx(40)   # COCO [x, y, w, h] to corners
    assert it["region"]["bbox"] == it["answer"] and it["question"].startswith('Locate "')
    c = load_wherewhat("chartqa", {"from_disk": tmp_path / "chartqa", "n": 6})
    assert all(int(x["id"].split("-")[1]) % 2 == 0 for x in c)            # rows with human_or_machine = human
    with pytest.raises(ValueError):
        load_wherewhat("chartqa", {"from_disk": tmp_path / "chartqa", "n": 7})
    assert sample_indices(300, 100, 0) == sample_indices(300, 300, 0)[:100]


def test_condition_setup_switches_the_model_for_instruct_conditions():
    from cuekeep.conditions.wherewhat import condition_setup
    cfg = {"model": {"id": "Qwen/Qwen3-VL-4B-Thinking", "max_new_tokens": 8192, "decoding": "greedy"},
           "models": {"instruct": {"id": "Qwen/Qwen3-VL-4B-Instruct", "max_new_tokens": 512, "answer_whole": True}},
           "datasets": {"refcoco": {}}, "condition": "i-refcoco-full",
           "conditions": {"i-refcoco-full": {"kind": "full", "dataset": "refcoco", "model": "instruct"},
                          "t-x": {"kind": "full", "dataset": "nope"}}}
    spec = condition_setup(cfg)
    assert spec["answer_whole"] and cfg["model"]["id"].endswith("Instruct") and cfg["model"]["max_new_tokens"] == 512
    assert "answer_whole" not in cfg["model"] and cfg["model"]["decoding"] == "greedy"
    with pytest.raises(ValueError):
        condition_setup({**cfg, "condition": "t-x", "model": {"id": "m"}})


# ----------------------------------------------------------------------------- analyses

def _rows(scores, cond, **extra):
    return [{"id": f"x{i}", "condition": cond, "score": float(s), "correct": s >= 1, "output_tokens": 100,
             "hit_cap": False, "think_closed": True, "parsed": True, "visible_visual_frac": 1.0, "wall_clock_s": 36.0,
             **extra} for i, s in enumerate(scores)]


def _acc(p, n=100, seed=0):
    """n scores in {0, 1} with exactly round(p x n) ones, shuffled."""
    k = round(p * n)
    v = [1] * k + [0] * (n - k)
    random.Random(seed).shuffle(v)
    return v


def _paired(base, change, seed=1):
    """`base` with `change` (signed count) of its 1s turned to 0 (negative) or 0s to 1 (positive)."""
    v, idx = list(base), list(range(len(base)))
    random.Random(seed).shuffle(idx)
    for i in idx:
        if change < 0 and v[i] == 1:
            v[i], change = 0, change + 1
        elif change > 0 and v[i] == 0:
            v[i], change = 1, change - 1
        if change == 0:
            break
    return v


def _write_run(root, exp, cond, rows):
    d = root / exp / cond
    d.mkdir(parents=True)
    (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "meta.json").write_text(json.dumps({"status": "ok"}))


def test_holm():
    adj = wa.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


def test_g17_keeps_datasets_above_the_floor_and_estimates_later_gates():
    runs = {}
    for m in "ti":
        for ds, (full, blank) in {"refcoco": (0.8, 0.1), "textvqa": (0.7, 0.2), "countbench": (0.9, 0.75),
                                  "chartqa": (0.6, 0.3)}.items():
            runs[f"{m}-{ds}-full"] = _rows(_acc(full), f"{m}-{ds}-full")
            runs[f"{m}-{ds}-blank"] = _rows(_acc(blank, seed=5), f"{m}-{ds}-blank")
    md, out = wa.analyze_g17(runs, {"floor_min_pts": 20, "estimate_jobs": 4, "estimate_items": 100})
    assert out["gate/keep/refcoco"] and out["gate/keep/textvqa"] and out["gate/keep/chartqa"]
    assert not out["gate/keep/countbench"]                 # 15 points < 20
    assert out["gate/pass"] is True and out["gate/kept"] == ["refcoco", "textvqa", "chartqa"]
    assert out["gate/est_hours"]["G18"] == pytest.approx(4 * 100 * 36 / 4 / 3600, abs=0.05)
    del runs["i-chartqa-blank"]
    assert wa.analyze_g17(runs, {"floor_min_pts": 20})[1]["gate/verdict"] == "incomplete"


@pytest.mark.parametrize("dW,dR,verdict", [(-40, -2, "holds"), (-40, -6, "borderline"), (-12, 0, "borderline"),
                                           (-5, 0, "negative"), (-15, -3, "holds")])
def test_g18_verdicts_and_baselines_from_e016(tmp_path, monkeypatch, dW, dR, verdict):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    full_w, full_r = _acc(0.9), _acc(0.7, seed=2)
    _write_run(tmp_path, "E016-where-what-floor", "t-refcoco-full", _rows(full_w, "t-refcoco-full"))
    _write_run(tmp_path, "E016-where-what-floor", "t-textvqa-full", _rows(full_r, "t-textvqa-full"))
    runs = {"t-refcoco-fastv": _rows(_paired(full_w, dW), "t-refcoco-fastv"),
            "t-textvqa-fastv": _rows(_paired(full_r, dR), "t-textvqa-fastv"),
            "t-refcoco-random": _rows(_paired(full_w, -20), "t-refcoco-random"),
            "t-textvqa-random": _rows(_paired(full_r, -1), "t-textvqa-random")}
    g = {"baseline_runs": ["runs/E016-where-what-floor"], "w_loss_min_pts": 15, "r_loss_max_pts": 3,
         "negative_below_pts": 10}
    md, out = wa.analyze_g18(runs, g)
    assert out["gate/d_W1_fastv"] == pytest.approx(dW) and out["gate/d_R1_fastv"] == pytest.approx(dR)
    assert out["gate/verdict"] == verdict and out["gate/pass"] == (verdict == "holds")
    assert set(out["gate/p_holm"]) == {"fastv W1", "fastv R1", "random W1", "random R1", "fastv − random W1"}


def test_g18_reports_missing_baselines(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    md, out = wa.analyze_g18({}, {"baseline_runs": ["runs/E016-where-what-floor"], "w_loss_min_pts": 15,
                                  "r_loss_max_pts": 3, "negative_below_pts": 10})
    assert out["gate/verdict"] == "incomplete" and "t-refcoco-full" in out["gate/missing"]


def _g19_runs(dW2_t, dR2_t, dW2_i, floor_ok=True):
    runs = {}
    base = {"countbench": _acc(0.8), "chartqa": _acc(0.6, seed=3)}
    for ds, v in base.items():
        runs[f"t-{ds}-full"] = _rows(v, f"t-{ds}-full")
        runs[f"t-{ds}-blank"] = _rows(_acc(0.2 if floor_ok else 0.7, seed=4), f"t-{ds}-blank")
        runs[f"t-{ds}-fastv"] = _rows(_paired(v, dW2_t if ds == "countbench" else dR2_t), f"t-{ds}-fastv")
        runs[f"t-{ds}-random"] = _rows(_paired(v, -5), f"t-{ds}-random")
    for ds in ("refcoco", "textvqa", "countbench", "chartqa"):
        v = base.get(ds, _acc(0.7, seed=6))
        runs[f"i-{ds}-full"] = _rows(v, f"i-{ds}-full")
        runs[f"i-{ds}-fastv"] = _rows(_paired(v, dW2_i if ds == "countbench" else -2), f"i-{ds}-fastv")
        runs[f"i-{ds}-random"] = _rows(_paired(v, -3), f"i-{ds}-random")
    return runs


G19 = {"floor_min_pts": 20, "split_max_pts": 10, "rescue_min_pts": 10}


def test_g19_split_and_rescue():
    md, out = wa.analyze_g19(_g19_runs(-30, -5, -45), G19)
    assert out["gate/split_pts"] == pytest.approx(-25) and out["gate/split_survives"] and out["gate/pass"]
    assert out["gate/rescue_pts"] == pytest.approx(15) and out["gate/rescues"]
    assert out["gate/verdict"] == "survives+rescue"
    md, out = wa.analyze_g19(_g19_runs(-12, -5, -15), G19)
    assert not out["gate/split_survives"] and not out["gate/rescues"] and out["gate/pass"] is False
    md, out = wa.analyze_g19(_g19_runs(-30, -5, -45, floor_ok=False), G19)
    assert out["gate/verdict"] == "floor_failed" and out["gate/pass"] is None


def _g20_runs(fastv_loss_w, div_w, div_r, down_w, down_r):
    runs = {}
    for ds in ("refcoco", "textvqa", "countbench", "chartqa"):
        w = ds in ("refcoco", "countbench")
        full = _acc(0.8, seed=hash(ds) % 100)
        fastv = _paired(full, -fastv_loss_w if w else -1)
        runs[f"t-{ds}-full"] = _rows(full, "full")
        runs[f"t-{ds}-fastv"] = _rows(fastv, "fastv", visible_visual_frac=0.25)
        runs[f"t-{ds}-divprune"] = _rows(_paired(fastv, div_w if w else div_r), "divprune", visible_visual_frac=0.25)
        runs[f"t-{ds}-downsample"] = _rows(_paired(fastv, down_w if w else down_r), "downsample",
                                           visible_visual_frac=0.26)
    return runs


G20 = {"recover_min": 0.5, "r_tolerance_pts": 3, "methods": ["divprune", "downsample"]}


def test_g20_selection_needs_both_w_cells_and_both_r_cells():
    md, out = wa.analyze_g20(_g20_runs(30, 16, -2, 5, 0), G20)      # DivPrune recovers 16/30 and stays within 3
    assert out["gate/meets/divprune"] and not out["gate/meets/downsample"] and out["gate/verdict"] == "selection"
    md, out = wa.analyze_g20(_g20_runs(30, 16, -5, 5, 0), G20)      # ... but loses 5 points on R
    assert out["gate/verdict"] == "budget" and out["gate/pass"] is False
    md, out = wa.analyze_g20(_g20_runs(0, 5, 0, 5, 0), G20)         # FastV lost nothing on W: no recovery
    assert out["gate/verdict"] == "budget" and out["gate/no_fastv_loss_on"] == ["W1", "W2"]


def test_g20_on_w1_and_r1_only():
    """E019 Amendment 2: W2 and R2 are neither needed nor read, and a reported method never decides."""
    g = {**G20, "datasets": ["refcoco", "textvqa"], "report_only": ["divprune-k0"]}
    def runs(div_w, div_r, k0_w):
        r = {k: v for k, v in _g20_runs(30, div_w, div_r, 5, 0).items() if k.split("-")[1] in ("refcoco", "textvqa")}
        for ds, d in (("refcoco", k0_w), ("textvqa", 0)):
            r[f"t-{ds}-divprune-k0"] = _rows(_paired([x["score"] for x in r[f"t-{ds}-fastv"]], d), "k0",
                                             visible_visual_frac=0.25)
        return r
    md, out = wa.analyze_g20(runs(16, -2, 0), g)
    assert out["gate/verdict"] == "selection" and set(out["gate/recovery/divprune"]) == {"W1"}
    assert set(out["gate/r_vs_fastv/divprune"]) == {"R1"} and "W2" not in md and "R2" not in md
    md, out = wa.analyze_g20(runs(5, 0, 28), g)                     # only the reported method recovers
    assert out["gate/verdict"] == "budget" and out["gate/pass"] is False
    assert "gate/meets/divprune-k0" not in out and out["gate/recovery/divprune-k0"]["W1"] > 0.5
    with pytest.raises(ValueError, match="gate.datasets"):
        wa.analyze_g20(runs(5, 0, 0), {**g, "datasets": ["refcoco"]})


def test_g21_gain_rule():
    base = _acc(0.6)
    runs = {"t-countbench-fastv-matched": _rows(base, "m"), "t-countbench-dstp": _rows(_paired(base, 4), "d", dstp_triggers=3),
            "t-chartqa-fastv-matched": _rows(base, "m"), "t-chartqa-dstp": _rows(_paired(base, -1), "d", dstp_triggers=1)}
    md, out = wa.analyze_g21(runs, {"gain_min_pts": 3})
    assert out["gate/gain_W2"] == pytest.approx(4) and out["gate/pass"] and out["gate/verdict"] == "fixes"
    runs["t-countbench-dstp"] = _rows(_paired(base, 2), "d")
    assert wa.analyze_g21(runs, {"gain_min_pts": 3})[1]["gate/verdict"] == "does_not_fix"


def test_box_diagnostics_by_third():
    full = [{"id": "a", "box_rel": [100, 100, 300, 200]}, {"id": "b", "box_rel": [100, 700, 300, 900]}]
    cond = [{"id": "a", "box_rel": [120, 100, 300, 150]}, {"id": "b", "box_rel": [100, 700, 300, 800]}]
    b = wa.box_diagnostics({"f": full, "c": cond}, "c", "f")
    assert b["n"] == 2 and b["shift_mean"]["top"]["bottom"] == -50 and b["shift_mean"]["bottom"]["bottom"] == -100
    assert b["shift_mean"]["top"]["left"] == 20 and b["shift_mean"]["middle"]["n"] == 0


# ----------------------------------------------------------------------------- item-level filter (2026-12-22)

def test_filter_rules_on_mixed_scores():
    runs = {"t-textvqa-full": _rows([1, 1, 0, 0.6, 0.3], "f"), "t-textvqa-blank": _rows([0, 1, 0, 0, 0], "b")}
    assert wa.filter_ids(runs, "t", "textvqa", "image_needed", 0.5) == {"x0", "x3"}
    assert wa.filter_ids(runs, "t", "textvqa", "blank_wrong", 0.5) == {"x0", "x2", "x3", "x4"}
    assert wa.filter_ids(runs, "i", "textvqa", "image_needed", 0.5) is None
    assert wa.parse_condition("t-countbench-fastv-matched") == ("t", "countbench", "fastv-matched")
    assert wa.parse_condition("analysis") is None and wa.parse_condition("t-mathverse-full") is None
    with pytest.raises(ValueError):
        wa.item_filter_settings({"item_filter": {"rule": "nope"}})


def _g18_filter_case(tmp_path):
    """RefCOCO: Full is right on x0 to x89 and No image on x0 to x9, so 80 items are kept. FastV loses x10 to x29
    (kept items) and gains x90 to x94 (not kept): -15 points on all items and -25 on the kept ones."""
    full_w = [1] * 90 + [0] * 10
    blank_w = [1] * 10 + [0] * 90
    fastv_w = [0 if 10 <= i < 30 else (1 if 90 <= i < 95 else v) for i, v in enumerate(full_w)]
    full_r, blank_r = _acc(0.7, seed=2), [0] * 100
    for c, v in {"t-refcoco-full": full_w, "t-refcoco-blank": blank_w, "t-textvqa-full": full_r,
                 "t-textvqa-blank": blank_r}.items():
        _write_run(tmp_path, "E016-where-what-floor", c, _rows(v, c))
    runs = {"t-refcoco-fastv": _rows(fastv_w, "t-refcoco-fastv"),
            "t-textvqa-fastv": _rows(_paired(full_r, -1), "t-textvqa-fastv"),
            "t-refcoco-random": _rows(_paired(full_w, -10), "t-refcoco-random"),
            "t-textvqa-random": _rows(_paired(full_r, -5), "t-textvqa-random")}
    g = {"baseline_runs": ["runs/E016-where-what-floor"], "w_loss_min_pts": 15, "r_loss_max_pts": 3,
         "negative_below_pts": 10}
    return runs, g


def test_filtered_readout_reports_the_quantities_without_a_verdict(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    runs, g = _g18_filter_case(tmp_path)
    md, out = wa.ANALYZERS["G18"](runs, g)
    plain_md, plain = wa.analyze_g18(runs, g)
    assert {k: v for k, v in out.items() if k.startswith("gate/")} == plain    # the gate itself is untouched
    assert out["gate/d_W1_fastv"] == pytest.approx(-15) and out["filtered/d_W1_fastv"] == pytest.approx(-25)
    assert out["filtered/n_items"] == {"t-refcoco": 80, "t-textvqa": 70}
    assert out["gate/verdict"] == "holds" and out["filtered/status"] == "reported"
    assert "filtered/verdict" not in out and "filtered/pass" not in out    # no threshold on a filtered population (F7)
    assert md.startswith(plain_md) and "## Filtered readout" in md
    assert md.count("**G18 verdict") == 1 and md.count("Rule: H1 holds") == 1   # only the gate's own rule and verdict
    # Full was read on the run the items were chosen on, so the blank_wrong reference follows
    assert out["filtered/full_read_from"]["t-refcoco"].startswith("the run the items were chosen on")
    assert out["filtered_blank_wrong/n_items"]["t-refcoco"] == 90
    assert out["filtered_blank_wrong/d_W1_fastv"] == pytest.approx(-100 * 15 / 90, abs=0.05)   # gate values are rounded to 0.1
    out_b = wa.ANALYZERS["G18"](runs, {**g, "item_filter": {"rule": "blank_wrong"}})[1]
    assert out_b["filtered/n_items"]["t-refcoco"] == 90 and out_b["filtered/d_W1_fastv"] == pytest.approx(-100 * 15 / 90, abs=0.05)
    assert not any(k.startswith("filtered_blank_wrong/") for k in out_b)


def test_filtered_readout_reads_full_from_its_rerun_when_there_is_one(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    runs, g = _g18_filter_case(tmp_path)
    full_w = [1] * 90 + [0] * 10
    rerun_w = [0 if 10 <= i < 15 else v for i, v in enumerate(full_w)]   # the rerun loses 5 of the 80 kept items
    _write_run(tmp_path, "E023-where-what-noise-floor", "t-refcoco-full-rerun", _rows(rerun_w, "t-refcoco-full-rerun"))
    _write_run(tmp_path, "E023-where-what-noise-floor", "t-textvqa-full-rerun", _rows(_acc(0.7, seed=2), "r"))
    md, out = wa.ANALYZERS["G18"](runs, g)
    assert out["filtered/full_read_from"] == {"t-refcoco": "E023's rerun (unbiased)", "t-textvqa": "E023's rerun (unbiased)"}
    assert out["filtered/d_W1_fastv"] == pytest.approx(100 * (60 - 75) / 80, abs=0.06)   # FastV 60/80 and the rerun 75/80, rounded to 0.1
    assert not any(k.startswith("filtered_blank_wrong/") for k in out)       # nothing biased left to compare with


def test_filtered_readout_without_a_source_or_with_an_error_leaves_the_gate_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))                     # no E016 runs here
    base = _acc(0.6)
    runs = {"t-countbench-fastv-matched": _rows(base, "m"), "t-countbench-dstp": _rows(_paired(base, 4), "d"),
            "t-chartqa-fastv-matched": _rows(base, "m"), "t-chartqa-dstp": _rows(_paired(base, -1), "d")}
    md, out = wa.ANALYZERS["G21"](runs, {"gain_min_pts": 3})
    assert out["gate/verdict"] == "fixes" and out["filtered/status"] == "incomplete"
    assert out["filtered/n_items"] == {"t-countbench": None, "t-chartqa": None}

    def boom(*a, **k):
        raise RuntimeError("no disk")

    monkeypatch.setattr(wa, "filtered_readout", boom)
    md, out = wa.ANALYZERS["G21"](runs, {"gain_min_pts": 3})
    assert out["gate/verdict"] == "fixes" and out["filtered/error"] == "RuntimeError: no disk"
    assert "Failed: RuntimeError: no disk" in md


def test_g17_filtered_readout_counts_the_kept_items(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    runs = {}
    for m in "ti":
        for ds in wa.DATASETS:
            runs[f"{m}-{ds}-full"] = _rows([1] * 80 + [0] * 20, f"{m}-{ds}-full")
            runs[f"{m}-{ds}-blank"] = _rows([1] * 5 + [0] * 95 if m == "t" else [1] * 10 + [0] * 90, f"{m}-{ds}-blank")
    md, out = wa.ANALYZERS["G17"](runs, {"floor_min_pts": 20, "estimate_jobs": 4, "estimate_items": 100})
    assert out["gate/pass"] is True
    assert out["filtered/n_items"]["t-refcoco"] == 75 and out["filtered/n_items"]["i-chartqa"] == 70
    assert "Kept for both models" in md and "refcoco 70" in md


# ----------------------------------------------------------------------------- scorer version 2 (F1, F5, 2026-12-22)

def test_chartqa_reads_a_percent_sign_as_a_unit_and_ignores_a_final_full_stop():
    from cuekeep.eval.wherewhat_scoring import SCORER_VERSION, score_chartqa
    def sc(ans, gold):                                                      # `ans`: the text after </think>
        return score_chartqa(ans, gold)
    assert SCORER_VERSION == 2 and sc("56.6", "56.6")["scorer"] == 2
    r = sc("The answer is 56.6%", "56.6")
    assert r["correct"] and r["score"] == 1.0 and r["official"] is False       # pix2struct reads 56.6% as 0.566
    assert sc("30%", "30")["correct"] and sc("56.6", "56.6%")["correct"]       # a "%" on either side only
    assert sc("56.6%", "0.566")["official"] is True                            # the official reading still counts
    assert sc("U.S.", "U.S.")["correct"] and sc("U.S.", "U.S.")["official"] is False
    assert not sc("0.79", "5.66")["correct"] and not sc("No", "Yes")["correct"]
    assert not sc("Lithuania Saudi Arabia", "[Lithuania, Saudi Arabia]")["correct"]   # list golds: Q30's audit, not here
    assert not sc("5.2%", "6.2")["correct"]                                    # a unit does not widen the tolerance
    assert sc("2016", "2015")["correct"]           # the 5 % tolerance on a year (Q30): pix2struct's, kept as published
    assert score_chartqa(None, "56.6") == {"pred": None, "correct": False, "score": 0.0, "parsed": False,
                                           "official": False, "scorer": 2}           # a trace that never closed


def test_textvqa_correct_means_three_references_give_the_answer():
    from cuekeep.eval.wherewhat_scoring import score_textvqa
    refs = lambda k: ["red"] * k + ["blue"] * (10 - k)                      # noqa: E731
    two, three, four = (score_textvqa("red", refs(k)) for k in (2, 3, 4))
    assert (two["correct"], two["score"]) == (False, pytest.approx(0.6))
    assert (three["correct"], three["score"]) == (True, pytest.approx(0.9))   # version 1 needed 1.0, i.e. four
    assert (four["correct"], four["score"]) == (True, 1.0)


def test_rows_of_an_older_scorer_are_scored_again_from_their_outputs(tmp_path, monkeypatch):
    import gzip
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    base = {"output_tokens": 50, "hit_cap": False, "think_closed": True, "parsed": True, "visible_visual_frac": 1.0,
            "wall_clock_s": 1.0, "model_key": "thinking", "condition": "t-chartqa-full"}
    rows = [{**base, "id": "c1", "dataset": "chartqa", "gold": "56.6", "score": 0.0, "correct": False},       # v1
            {**base, "id": "c2", "dataset": "chartqa", "gold": "7", "score": 1.0, "correct": True},           # v1, same
            {**base, "id": "c3", "dataset": "chartqa", "gold": "56.6", "score": 0.0, "correct": False, "scorer": 2}]
    d = tmp_path / "E016-where-what-floor" / "t-chartqa-full"
    _write_run(tmp_path, "E016-where-what-floor", "t-chartqa-full", rows)
    with gzip.open(d / "outputs.jsonl.gz", "wt") as f:
        for i, t in [("c1", "<think>a</think>56.6%"), ("c2", "<think>a</think>7"), ("c3", "<think>a</think>56.6%")]:
            f.write(json.dumps({"id": i, "text": t}) + "\n")
    wa._RESCORED.clear()
    got = {r["id"]: r for r in wa.current_rows(d)}
    assert got["c1"]["score"] == 1.0 and got["c1"]["stored_score"] == 0.0 and got["c1"]["stored_scorer"] == 1
    assert got["c1"]["official"] is False and got["c2"]["score"] == 1.0
    assert got["c3"]["score"] == 0.0 and "stored_score" not in got["c3"]     # already version 2: kept as stored
    assert wa._RESCORED[str(d)] == {"rows": 3, "rescored": 2, "changed": 1, "no_outputs": 0}
    (d / "outputs.jsonl.gz").unlink()                                        # without outputs: kept, and counted
    wa._RESCORED.clear()
    assert wa.current_rows(d)[0]["score"] == 0.0 and wa._RESCORED[str(d)]["no_outputs"] == 2
    wa._RESCORED.clear()


def test_g24_compares_each_threshold_with_the_rerun_noise(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    full = [1] * 50 + [0] * 50
    rerun = [0 if i < 5 else (1 if 50 <= i < 55 else v) for i, v in enumerate(full)]   # 10 items flip, 5 each way
    _write_run(tmp_path, "E016-where-what-floor", "t-refcoco-full", _rows(full, "t-refcoco-full"))
    runs = {"t-refcoco-full-rerun": _rows(rerun, "t-refcoco-full-rerun")}
    g = {"baseline_runs": ["runs/E016-where-what-floor"],
         "checks": [{"name": "loss 15", "pts": 15, "deltas": [["t-refcoco-fastv", "t-refcoco-full"]]},
                    {"name": "tolerance 3", "pts": 3, "deltas": [["t-refcoco-fastv", "t-refcoco-full"]]},
                    {"name": "two cells 10", "pts": 10, "deltas": [["t-refcoco-fastv", "t-refcoco-full"],
                                                                  ["t-textvqa-fastv", "t-textvqa-full"]]}]}
    md, out = wa.ANALYZERS["G24"](runs, g)
    sd = 100 * (10 / 99 / 100) ** 0.5                                         # sd of the mean of ten ±1 among 100
    n = out["gate/noise"]["t-refcoco-full"]
    assert n["n"] == 100 and n["diff_pts"] == 0 and n["sd_pts"] == pytest.approx(sd, abs=1e-3)
    assert n["score_changed"] == pytest.approx(0.1)
    c = out["gate/checks"]
    assert c["loss 15"]["above_noise"] and c["loss 15"]["band_pts"] == pytest.approx(1.96 * sd, abs=0.05)
    assert not c["tolerance 3"]["above_noise"]
    assert c["two cells 10"]["band_pts"] is None and not c["two cells 10"]["above_noise"]   # no TextVQA rerun at all
    assert out["gate/verdict"] == "inside_noise" and out["gate/pass"] is False
    assert out["gate/inside_noise"] == ["tolerance 3", "two cells 10"]
    assert "t-refcoco-full (Full's noise stands in)" in c["loss 15"]["noise_from"]


def test_a_verdict_that_depends_on_the_scorer_version_is_flagged(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    def fake(runs, g, dirs=None, brief=False, **_):
        v = sum(r["score"] for r in runs["t-chartqa-fastv"])
        return "## t", {"gate/verdict": "high" if v > 0 else "low", "gate/pass": v > 0}
    rows = [{"id": "c1", "dataset": "chartqa", "gold": "1", "score": 1.0, "correct": True,
             "stored_score": 0.0, "stored_correct": False}]
    def rescored(d, r=None):
        wa._RESCORED[str(d)] = {"rows": 1, "rescored": 1, "changed": 1, "no_outputs": 0}
        return r
    monkeypatch.setattr(wa, "current_rows", rescored)
    md, out = wa.with_item_filter(None, fake)({"t-chartqa-fastv": rows}, {}, dirs={"t-chartqa-fastv": tmp_path})
    assert out["gate/verdict"] == "high" and out["scorer_v1/verdict"] == "low"
    assert out["scorer/verdict_depends_on_version"] is True and "do not record" in md


def test_a_cell_with_no_kept_item_is_incomplete_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path))
    runs, g = _g18_filter_case(tmp_path)
    for ds in ("refcoco", "textvqa"):                       # nothing is right with Full: nothing is kept
        _write_run(tmp_path, "E016b", f"t-{ds}-full", _rows([0] * 100, f"t-{ds}-full"))
        _write_run(tmp_path, "E016b", f"t-{ds}-blank", _rows([0] * 100, f"t-{ds}-blank"))
    _, out = wa.ANALYZERS["G18"](runs, {**g, "baseline_runs": ["runs/E016b"], "item_filter": {"source": "runs/E016b"}})
    assert "filtered/error" not in out and out["filtered/status"] == "incomplete"
