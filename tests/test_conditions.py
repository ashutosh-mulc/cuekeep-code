"""Gates G11–G13 without a model: masking policies on hand-built tensors, box → token mapping, blank images,
chart pairs, scoring, statistics, and the gate rules at their boundaries."""
import math
import random

import pytest

torch = pytest.importorskip("torch")

from cuekeep.conditions.masking import DSTP, FastV, RegionMask, head_softmax  # noqa: E402
from cuekeep.conditions.regions import bbox_to_cells, blank_like, random_rect_like, rect_positions  # noqa: E402
from cuekeep.eval.gate_stats import mcnemar_exact, paired_diff, wilson  # noqa: E402


class _Mod:
    def __init__(self, scaling):
        self.scaling = scaling


# ----------------------------------------------------------------------------- policies

def _prefill(P=10, vs=2, ve=8, H=4, kvh=2, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, H, P, d, generator=g)
    k = torch.randn(1, kvh, P, d, generator=g)
    return q, k


def test_head_softmax_matches_repeat_kv_layout():
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(6, 4, generator=g), torch.randn(2, 5, 4, generator=g)       # H=6, kvh=2 → grp 3
    got = head_softmax(q, k, 0.5)
    want = torch.stack([torch.softmax(0.5 * (q[h] @ k[h // 3].T), -1) for h in range(6)])
    assert torch.allclose(got, want, atol=1e-6)


def test_fastv_ranks_by_last_prompt_token_and_hides_the_rest_from_layer_k():
    P, vs, ve = 10, 2, 8
    q, k = _prefill(P, vs, ve)
    pol = FastV((vs, ve), P, keep_ratio=0.5, k_layer=2)
    assert pol.keep_n == 3
    pol.observe(0, _Mod(0.3), q, k, pos0=0)                     # not the ranking layer
    assert pol.keep is None
    pol.observe(1, _Mod(0.3), q, k, pos0=0)                     # layer K-1, prefill
    att = head_softmax(q[0, :, P - 1], k[0], 0.3).mean(0)[vs:ve]
    assert set(torch.nonzero(pol.keep).flatten().tolist()) == set(torch.topk(att, 3).indices.tolist())
    assert pol.hidden(1, 0, P, P, "cpu") is None                # layers below K see everything
    row_from, hid, first = pol.hidden(2, 0, P, P, "cpu")
    assert row_from == 0 and hid.dtype == torch.bool and hid.shape == (P,)
    assert torch.equal(hid[vs:ve], ~pol.keep) and not hid[:vs].any() and not hid[ve:].any()
    assert first == vs + int(torch.nonzero(~pol.keep)[0])
    assert pol.visible_fraction(0) == pytest.approx(0.5)


def test_fastv_keep_all_hides_nothing():
    q, k = _prefill()
    pol = FastV((2, 8), 10, keep_ratio=1.0)
    pol.observe(1, _Mod(0.3), q, k, 0)
    assert pol.hidden(3, 0, 10, 10, "cpu") is None


def _dstp_setup(tau=0.75, window=3):
    """6 visual tokens with orthogonal keys, so attention is controlled by the query direction."""
    P, vs, ve, d = 9, 1, 7, 8
    k = torch.zeros(1, 1, P, d)
    for j in range(6):
        k[0, 0, vs + j, j] = 1.0
    q = torch.zeros(1, 1, P, d)
    q[0, 0, P - 1, :3] = 4.0                                    # prefill attends to visual 0, 1, 2
    pol = DSTP((vs, ve), P, keep_ratio=0.5, k_layer=2, tau=tau, window=window)
    pol.observe(1, _Mod(1.0), q, k, 0)                          # FastV ranking + DSTP anchor at layer 1
    return pol, k, P, vs


def _step(pol, k, P, weights, step):
    kk = torch.cat([k, torch.zeros(1, 1, step, k.shape[-1])], dim=2)    # cache grows by one per step
    q = torch.zeros(1, 1, 1, k.shape[-1])
    for j, w in weights.items():
        q[0, 0, 0, j] = w
    pol.observe(1, _Mod(1.0), q, kk, pos0=P - 1 + step)


SAME = {0: 4.0, 1: 4.0, 2: 4.0}                  # the anchor's direction: s = 1
SHIFT = {0: 3.0, 3: 4.0, 4: 4.0, 5: 4.0}         # retained attention collapses onto token 0 (s ≈ 0.63); top-3 is {3, 4, 5}


def test_dstp_triggers_readmits_for_l_steps_then_reverts():
    pol, k, P, vs = _dstp_setup(window=3)
    assert set(torch.nonzero(pol.keep).flatten().tolist()) == {0, 1, 2}
    _step(pol, k, P, SAME, 1)
    assert pol.triggers == [] and pol.scores[-1][1] == pytest.approx(1.0)
    _step(pol, k, P, SHIFT, 2)
    assert pol.triggers == [2] and pol.scores[-1][1] == pytest.approx(0.633, abs=0.01)
    assert set(torch.nonzero(pol.active()).flatten().tolist()) == {0, 1, 2, 3, 4, 5}       # Eq. 7: k* = 2k here
    assert pol.readmitted == [3] and pol.visible_fraction(2) == 1.0
    for s in (3, 4):                                             # window open: no detection, the set is kept
        _step(pol, k, P, SHIFT, s)
        assert pol.triggers == [2] and pol.scores[-1][0] == 2 and int(pol.active().sum()) == 6
    _step(pol, k, P, SHIFT, 5)                                   # steps 2, 3, 4 done (L = 3): revert, no detection
    assert torch.equal(pol.active(), pol.keep) and pol.scores[-1][0] == 2
    _step(pol, k, P, SHIFT, 6)                                   # detection resumes
    assert pol.triggers == [2, 6]


def test_dstp_never_triggers_below_threshold():
    pol, k, P, vs = _dstp_setup(tau=-2.0)
    for s in range(1, 6):
        _step(pol, k, P, SHIFT, s)
    assert pol.triggers == [] and torch.equal(pol.active(), pol.keep) and len(pol.scores) == 5


def test_region_mask_rows_and_visible_fraction():
    pol = RegionMask((2, 12), prompt_len=20, positions=[3, 4, 5], from_step=4)
    assert pol.row_from == 23
    assert pol.hidden(0, 0, 20, 20, "cpu") is None                       # prefill: rows ≤ 19 < 23
    assert pol.hidden(5, 22, 1, 23, "cpu") is None                       # step 3
    row_from, hid, first = pol.hidden(5, 23, 1, 24, "cpu")               # step 4
    assert row_from == 23 and first == 3 and hid.nonzero().flatten().tolist() == [3, 4, 5]
    assert pol.visible_fraction(3) == 1.0 and pol.visible_fraction(4) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        RegionMask((2, 12), 20, [1], 0)                                  # outside the visual span


# ----------------------------------------------------------------------------- regions and images

def test_bbox_to_cells_and_positions():
    # 800 x 600 image, 25 x 19 merged grid (32-px cells after resizing to 800 x 608)
    r = bbox_to_cells([357.2, 111.7, 408.5, 529.0], (800, 600), 19, 25)
    assert r == (3, 17, 11, 13)
    pos = rect_positions((1, 3, 2, 4), span_start=100, grid_w=10)
    assert pos == [112, 113, 122, 123]
    with pytest.raises(ValueError):
        bbox_to_cells([10, 10, 5, 20], (100, 100), 4, 4)


def test_random_rect_same_shape_disjoint_and_seeded():
    key = (3, 17, 11, 13)
    for i in range(50):
        r, overlaps = random_rect_like(key, 19, 25, f"item-{i}")
        assert not overlaps and (r[1] - r[0], r[3] - r[2]) == (14, 2)
        assert r[1] <= key[0] or key[1] <= r[0] or r[3] <= key[2] or key[3] <= r[2]
        assert random_rect_like(key, 19, 25, f"item-{i}")[0] == r
    big, overlaps = random_rect_like((0, 19, 0, 20), 19, 25, "x")       # no disjoint placement exists
    assert overlaps and big != (0, 19, 0, 20)


def test_blank_images_keep_size():
    from PIL import Image
    img = Image.new("RGB", (37, 21), (10, 200, 30))
    g, m = blank_like(img, "gray"), blank_like(img, "mean")
    assert g.size == m.size == (37, 21)
    assert g.getpixel((5, 5)) == (128, 128, 128) and m.getpixel((0, 0)) == (10, 200, 30)


# ----------------------------------------------------------------------------- chart pairs

def test_chart_pairs_only_the_edited_mark_changes(tmp_path):
    pytest.importorskip("matplotlib")
    from cuekeep.data.chart_pairs import build_pairs, load_pairs, pair_items, synthetic_tables
    m = build_pairs(synthetic_tables(40, 7), str(tmp_path / "a"), 9, seed=7, size=(400, 300))
    assert m["n_pairs"] == 9 and m["kinds"] == {"argmax": 3, "argmin": 3, "compare": 3}
    pairs = load_pairs(str(tmp_path / "a"))
    for p in pairs:
        assert p["gold_orig"] != p["gold_edit"]
        x0, y0, x1, y1 = p["diff_bbox"]
        bx0, by0, bx1, by1 = p["edit_bbox"]
        assert bx0 - 1 <= x0 and by0 - 1 <= y0 and x1 <= bx1 + 1 and y1 <= by1 + 1
        if p["kind"] != "compare":
            vo, ve = p["values_orig"], p["values_edit"]
            pick = max if p["kind"] == "argmax" else min
            assert p["labels"][vo.index(pick(vo))] == p["gold_orig"] and p["labels"][ve.index(pick(ve))] == p["gold_edit"]
    m2 = build_pairs(synthetic_tables(40, 7), str(tmp_path / "b"), 9, seed=7, size=(400, 300))
    assert m2["pixels_sha256"] == m["pixels_sha256"]                    # deterministic
    items = pair_items(pairs[:2], str(tmp_path / "a"))
    assert [it["id"].rsplit("-", 1)[1] for it in items] == ["orig", "edit", "orig", "edit"]
    assert items[1]["region"]["bbox"] == pairs[0]["mark_bbox"]["edit"] and items[0]["image"].size == (400, 300)


def test_chartqa_table_reader(tmp_path):
    from cuekeep.data.chart_pairs import read_chartqa_tables
    (tmp_path / "t1.csv").write_text("Country,Exports (bn)\nChile,12.5\nPeru,30\nSpain,44.1\nKenya,8\nJapan,61\n")
    (tmp_path / "t2.csv").write_text("Year,A,B\n2019,1,2\n2020,x,3\n")                  # non-numeric: skipped
    (tmp_path / "t3.csv").write_text("Brand,Share\nA,1\nAB,2\nC,3\nD,4\n")               # label inside another: skipped
    t = read_chartqa_tables(str(tmp_path), 5, 0)
    assert len(t) == 1 and t[0].labels[:2] == ["Chile", "Peru"] and t[0].values[1] == 30.0


# ----------------------------------------------------------------------------- scoring

def test_score_chart():
    from cuekeep.data.chart_pairs import score_chart
    labels = ["Chile", "Peru", "Spain"]
    assert score_chart("hmm</think>\n\nPeru", "Peru", "argmax", labels)["correct"]
    assert score_chart("Peru maybe</think> The answer is \\boxed{Chile}.", "Chile", "argmin", labels)["correct"]
    s = score_chart("x</think> Chile, not Peru", "Peru", "argmax", labels)
    assert s["pred"] == "Chile" and s["ambiguous"]
    assert score_chart("No wait</think> Yes.", "Yes", "compare", labels)["correct"]
    assert score_chart("Peru Peru Peru", "Peru", "argmax", labels)["pred"] is None     # cut by the cap


def test_score_mathverse():
    from cuekeep.eval.scoring import score_mathverse
    assert score_mathverse("think</think> The answer is \\boxed{D}", "D", "multi-choice")["correct"]
    assert not score_mathverse("A B C D options", "D", "multi-choice")["parsed"]     # no </think>
    assert score_mathverse("</think> 140°", "140°", "free-form")["correct"]
    assert score_mathverse("</think> \\boxed{2\\sqrt{3}}", "2\\sqrt{3}", "free-form")["correct"]
    assert score_mathverse("</think> \\boxed{\\frac{1}{2}}", "0.5", "free-form")["correct"]
    assert score_mathverse("</think> The length is 13 cm.", "13", "free-form")["correct"]
    assert not score_mathverse("</think> \\boxed{12}", "13", "free-form")["correct"]


def test_mathverse_selection_is_paired_across_versions():
    from PIL import Image
    from cuekeep.data.mathverse import load_mathverse

    class FakeDS:
        def __init__(self):
            self.rows = []
            for p in range(12):
                for v in ("Text Dominant", "Vision Dominant", "Vision Only"):
                    self.rows.append({"sample_index": f"{p}-{v[0]}", "problem_index": str(p + 1), "problem_version": v,
                                      "image": Image.new("RGB", (8, 8)), "answer": "A", "question_type": "multi-choice",
                                      "query_cot": f"q{p}{v}"})

        def __getitem__(self, i):
            if isinstance(i, str):
                return [r[i] for r in self.rows]
            return self.rows[i]

    cfg = {"version": "vision_dominant", "role": "dev", "dev_size": 8, "limit": 5}
    vd = load_mathverse(cfg, ds=FakeDS())
    vo = load_mathverse({**cfg, "version": "vision_only"}, ds=FakeDS())
    assert [r["meta"]["problem_index"] for r in vd] == [r["meta"]["problem_index"] for r in vo]
    assert {r["row_extra"]["arm"] for r in vd} == {"vd"} and vd[0]["meta"]["version"] == "Vision Dominant"


# ----------------------------------------------------------------------------- statistics

def test_wilson_mcnemar_bootstrap():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    assert wilson(0, 10)[0] == 0.0
    assert mcnemar_exact(10, 2) == pytest.approx(2 * sum(math.comb(12, i) for i in range(3)) / 2 ** 12)
    assert mcnemar_exact(0, 0) == 1.0
    rng = random.Random(0)
    x = [rng.random() < 0.8 for _ in range(200)]
    y = [a and rng.random() < 0.9 for a in x]
    d = paired_diff(x, y, n_boot=4000, seed=1)
    assert d["lo"] <= d["diff"] <= d["hi"] and d["diff"] > 0
    assert paired_diff(x, y, n_boot=4000, seed=1) == d                     # seeded


# ----------------------------------------------------------------------------- gate rules

def _row(i, cond, correct, pred=None, **kw):
    return {"id": i, "condition": cond, "correct": correct, "extracted_answer": pred, "output_tokens": 10,
            "hit_cap": False, "think_closed": True, "visible_visual_frac": 1.0, **kw}


@pytest.mark.parametrize("blank_right,verdict", [(56, "priors"), (55, "priors"), (54, "inconclusive"),
                                                   (46, "inconclusive"), (45, "image_matters")])
def test_g11_rule_boundaries(blank_right, verdict):
    from cuekeep.eval.gate_analysis import analyze_g11
    g = {"deciding_arm": "vd", "arms": ["vd"], "conditions": {"full": "full", "fastv": "fastv33", "dstp": "dstp", "blank": "blank"},
         "priors_margin_points": 5, "image_matters_points": 15, "max_hit_cap_rate": 0.15}
    runs = {f"vd/{c}": [_row(f"m{i}", c, i < n, arm="vd") for i in range(100)]
            for c, n in (("full", 70), ("fastv33", 60), ("dstp", 65), ("blank", blank_right))}
    md, s = analyze_g11(runs, g)
    assert s["gate/verdict"] == verdict and s["gate/pass"] == (verdict == "image_matters")
    assert s["gate/fastv_minus_blank_points"] == pytest.approx(60 - blank_right)
    assert s["gate/flag_truncation"] is False


def test_g12_hidden_failure_and_budget_check():
    from cuekeep.eval.gate_analysis import analyze_g12
    g = {"full": "full", "pruned": ["fastv33", "dstp", "fastv-matched"], "dstp": "dstp", "fastv_matched": "fastv-matched",
         "single_within_points": 5, "pair_drop_points": 10, "collapse_rise_points": 10}

    def pairs(cond, n_collapse):
        rows = []
        for p in range(100):
            if p < n_collapse:   # same answer on both images: right on orig, wrong on edit
                o, e = (True, "A"), (False, "A")
            elif p < 2 * n_collapse:   # compensating: wrong on orig only, different answers
                o, e = (False, "C"), (True, "B")
            else:
                o, e = (True, "A"), (True, "B")
            rows += [_row(f"p{p}-orig", cond, o[0], o[1], pair_id=f"p{p}", role="orig", gold="A"),
                     _row(f"p{p}-edit", cond, e[0], e[1], pair_id=f"p{p}", role="edit", gold="B")]
        return rows

    runs = {"full": pairs("full", 0), "fastv33": pairs("fastv33", 12), "dstp": pairs("dstp", 2),
            "fastv-matched": pairs("fastv-matched", 2)}
    md, s = analyze_g12(runs, g)
    # fastv33: single drop 12, pair drop 24, collapse +12 → gap but not c1; dstp: small changes
    assert s["gate/fastv33/single_drop_points"] == pytest.approx(12) and s["gate/fastv33/c3"]
    assert s["gate/verdict"] == "uniform_damage" and s["gate/pass"] is True
    assert s["gate/dstp_gain_is_budget"] is True


def test_g13_rules():
    from cuekeep.eval.gate_analysis import analyze_g13
    g = {"full": "full", "late_frac": 0.5, "front_early_min": 0.2, "front_late_max": 0.05, "spread_late_min": 0.1}

    def rm(region, frac, n_changed):
        return [_row(f"i{i}", f"{region}-{frac}", True, "X" if i < n_changed else "A", kind="region_mask", region=region,
                     mask_from_frac=frac, ref_answer="A", prefix_match=True) for i in range(30)]

    runs = {"key-f0": rm("key", 0.0, 12), "key-f50": rm("key", 0.5, 1), "rand-f0": rm("random", 0.0, 2),
            "rand-f50": rm("random", 0.5, 0)}
    assert analyze_g13(runs, g)[1]["gate/verdict"] == "front_loaded"
    runs["key-f0"] = rm("key", 0.0, 6)                     # exactly 20 %: not > 20 %
    assert analyze_g13(runs, g)[1]["gate/verdict"] == "intermediate"
    runs["key-f0"] = rm("key", 0.0, 12)
    runs["key-f50"] = rm("key", 0.5, 3)                    # exactly 10 %: not > 10 %, not < 5 %
    assert analyze_g13(runs, g)[1]["gate/verdict"] == "intermediate"
    runs["key-f50"] = rm("key", 0.5, 4)
    assert analyze_g13(runs, g)[1]["gate/verdict"] == "spread"
    runs["key-f0"] = rm("key", 0.0, 2)
    s = analyze_g13(runs, g)[1]
    assert s["gate/verdict"] == "mapping_or_task_wrong" and s["gate/pass"] is False
