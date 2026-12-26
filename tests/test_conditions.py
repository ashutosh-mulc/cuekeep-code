"""Gates G11 to G13 without a model: masking policies on tensors built by hand, the mapping from a box to tokens,
blank images, chart pairs, scoring, statistics, and the gate rules at their boundaries."""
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
    q, k = torch.randn(6, 4, generator=g), torch.randn(2, 5, 4, generator=g)       # H=6 and kvh=2, so grp is 3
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


def _dstp_setup(tau=0.75, window=3, apply_from="next"):
    """6 visual tokens with orthogonal keys, so attention is controlled by the query direction."""
    P, vs, ve, d = 9, 1, 7, 8
    k = torch.zeros(1, 1, P, d)
    for j in range(6):
        k[0, 0, vs + j, j] = 1.0
    q = torch.zeros(1, 1, P, d)
    q[0, 0, P - 1, :3] = 4.0                                    # prefill attends to visual 0, 1, 2
    pol = DSTP((vs, ve), P, keep_ratio=0.5, k_layer=2, tau=tau, window=window, apply_from=apply_from)
    pol.observe(1, _Mod(1.0), q, k, 0)                          # FastV ranking + DSTP anchor at layer 1
    return pol, k, P, vs


def _step(pol, k, P, weights, step):
    kk = torch.cat([k, torch.zeros(1, 1, step, k.shape[-1])], dim=2)    # cache grows by one per step
    q = torch.zeros(1, 1, 1, k.shape[-1])
    for j, w in weights.items():
        q[0, 0, 0, j] = w
    pol.observe(1, _Mod(1.0), q, kk, pos0=P - 1 + step)


SAME = {0: 4.0, 1: 4.0, 2: 4.0}                  # the anchor's direction: s = 1
SHIFT = {0: 3.0, 3: 4.2, 4: 4.1, 5: 4.0}         # the retained attention collapses onto token 0 (s is about 0.63). Eq. 6 takes the top 3
                                                  # is {0, 3, 4}: token 0 among the retained, 3 and 4 among the rest


def test_dstp_uses_the_readmitted_set_from_the_step_after_the_trigger():
    """Fig. 6(b): the set chosen at step l feeds step l+1. L = 3: steps 3, 4, 5 after a trigger at step 2."""
    pol, k, P, vs = _dstp_setup(window=3)
    seen = {}
    for s in range(1, 10):
        _step(pol, k, P, SAME if s == 1 else SHIFT, s)
        seen[s] = int(pol.active().sum())
    assert pol.triggers == [2, 6]                                # the same trigger steps as with apply_from="same"
    assert seen == {1: 3, 2: 3, 3: 5, 4: 5, 5: 5, 6: 3, 7: 5, 8: 5, 9: 5}
    assert pol.summary()["dstp_apply_from"] == "next"


def test_dstp_same_step_variant_readmits_for_l_steps_then_reverts():
    pol, k, P, vs = _dstp_setup(window=3, apply_from="same")     # the runs before 2026-12-23
    assert set(torch.nonzero(pol.keep).flatten().tolist()) == {0, 1, 2}
    _step(pol, k, P, SAME, 1)
    assert pol.triggers == [] and pol.scores[-1][1] == pytest.approx(1.0)
    _step(pol, k, P, SHIFT, 2)
    assert pol.triggers == [2] and pol.scores[-1][1] == pytest.approx(0.633, abs=0.01)
    assert set(torch.nonzero(pol.active()).flatten().tolist()) == {0, 1, 2, 3, 4}          # Eq. 7: k* = 2k - 1
    assert pol.readmitted == [2] and pol.visible_fraction(2) == pytest.approx(5 / 6)
    for s in (3, 4):                                             # window open: no detection, the set is kept
        _step(pol, k, P, SHIFT, s)
        assert pol.triggers == [2] and pol.scores[-1][0] == 2 and int(pol.active().sum()) == 5
    _step(pol, k, P, SHIFT, 5)                                   # steps 2, 3, 4 done (L = 3): revert, no detection
    assert torch.equal(pol.active(), pol.keep) and pol.scores[-1][0] == 2
    _step(pol, k, P, SHIFT, 6)                                   # detection resumes
    assert pol.triggers == [2, 6]


def test_dstp_never_triggers_below_threshold():
    pol, k, P, vs = _dstp_setup(tau=-2.0)
    for s in range(1, 6):
        _step(pol, k, P, SHIFT, s)
    assert pol.triggers == [] and torch.equal(pol.active(), pol.keep) and len(pol.scores) == 5


def test_dstp_with_forced_close_is_refused_when_resolved():
    from cuekeep.conditions.runner import resolve_condition, unsupported
    cfg = {"condition": "dstp", "forced_close": {"budget": 8},
           "conditions": {"dstp": {"kind": "dstp", "keep_ratio": 0.33}, "fastv": {"kind": "fastv", "keep_ratio": 0.33}}}
    with pytest.raises(ValueError, match="forced_close does not support DSTP"):
        resolve_condition(cfg)
    assert resolve_condition({**cfg, "condition": "fastv"})["kind"] == "fastv"
    assert resolve_condition({**cfg, "forced_close": None})["kind"] == "dstp"
    assert unsupported({}, {"kind": "dstp"}) is None


def test_region_mask_rows_and_visible_fraction():
    pol = RegionMask((2, 12), prompt_len=20, positions=[3, 4, 5], from_step=4)
    assert pol.row_from == 23
    assert pol.hidden(0, 0, 20, 20, "cpu") is None                       # prefill: every row is at most 19, which is below 23
    assert pol.hidden(5, 22, 1, 23, "cpu") is None                       # step 3
    row_from, hid, first = pol.hidden(5, 23, 1, 24, "cpu")               # step 4
    assert row_from == 23 and first == 3 and hid.nonzero().flatten().tolist() == [3, 4, 5]
    assert pol.visible_fraction(3) == 1.0 and pol.visible_fraction(4) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        RegionMask((2, 12), 20, [1], 0)                                  # outside the visual span


# ----------------------------------------------------------------------------- regions and images

def test_downsample_can_take_its_size_from_a_finished_run(tmp_path):
    import json

    from cuekeep.conditions.runner import resolve_condition

    def fake(name, rows, status="ok"):
        d = tmp_path / name
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"status": status}))
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def cfg(**spec):
        return {"condition": "small", "conditions": {"small": {"kind": "downsample", **spec}}}

    rows = [{"id": "a", "visible_visual_frac": 0.9, "visible_by_cap": {"8192": 0.40}},
            {"id": "b", "visible_visual_frac": 0.9, "visible_by_cap": {"8192": 0.43}}]
    fake("sched", rows)
    fake("running", rows, status="running")
    got = resolve_condition(cfg(token_ratio_from_run="sched", share_at_cap=8192), tmp_path / "small")
    assert got["token_ratio"] == 0.415 and "sched" in got["token_ratio_source"] and "8192" in got["token_ratio_source"]
    assert resolve_condition(cfg(token_ratio_from_run="sched"), tmp_path / "small")["token_ratio"] == 0.9
    with pytest.raises(ValueError, match="not both"):
        resolve_condition(cfg(token_ratio_from_run="sched", token_ratio=0.5), tmp_path / "small")
    with pytest.raises(RuntimeError, match="not finished"):
        resolve_condition(cfg(token_ratio_from_run="running"), tmp_path / "small")
    with pytest.raises(FileNotFoundError):
        resolve_condition(cfg(token_ratio_from_run="nowhere"), tmp_path / "small")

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


def test_score_mathverse_letter_case_and_odd_numbers():
    from cuekeep.eval.scoring import score_mathverse
    # the keyword in any case, the letter upper case only: a lower-case word is not an option
    r = score_mathverse("</think> The answer is a right angle", "A", "multi-choice")
    assert r["pred"] is None and not r["correct"] and not r["parsed"]
    for text in ("</think> ANSWER IS B", "</think> Answer: **B**", "</think> the option is (B)", "</think> \\boxed{B}"):
        assert score_mathverse(text, "B", "multi-choice")["correct"], text
    # text that only looks numeric, or a zero denominator, is no number (it used to raise and stop the run)
    for pred in ("\\boxed{3/0}", "\\boxed{\\frac{1}{0}}", "\\boxed{.}", "\\boxed{1.2.3}", "\\boxed{.\\pi}",
                 "\\boxed{\\sqrt{.}}"):
        assert score_mathverse("</think> " + pred, "7", "free-form")["correct"] is False, pred
    assert score_mathverse("</think> 2", ".", "free-form")["correct"] is False
    # tolerance: 1e-2 x max(1, |gold|), which is 1 % relative from 1 up and 0.01 absolute below 1
    assert score_mathverse("</think> 1.009", "1", "free-form")["correct"]
    assert not score_mathverse("</think> 1.011", "1", "free-form")["correct"]
    assert score_mathverse("</think> 0.009", "0.001", "free-form")["correct"]
    assert score_mathverse("</think> 1009", "1000", "free-form")["correct"]
    assert not score_mathverse("</think> 1011", "1000", "free-form")["correct"]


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
    assert "within the 15 % limit" in md
    md, s = analyze_g11(runs, {**g, "max_hit_cap_rate": 0.2})
    assert "within the 20 % limit" in md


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
    # fastv33: single drop 12, pair drop 24, collapse +12, so there is a gap but c1 fails. dstp: small changes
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


def test_g13_prefix_rate_counts_only_known_prefixes():
    from cuekeep.eval.gate_analysis import analyze_g13
    g = {"full": "full", "late_frac": 0.5, "front_early_min": 0.2, "front_late_max": 0.05, "spread_late_min": 0.1}

    def rm(region, frac, prefix):
        return [_row(f"i{i}", f"{region}-{frac}", True, "A", kind="region_mask", region=region, mask_from_frac=frac,
                     ref_answer="A", prefix_match=prefix(i)) for i in range(10)]

    runs = {"key-f0": rm("key", 0.0, lambda i: None),                       # reference token ids missing
            "rand-f0": rm("random", 0.0, lambda i: None if i < 5 else i < 8),  # 3 of the 5 known are intact
            "full": [_row(f"i{i}", "full", True, "A", kind="full", ref_answer="A", prefix_match=None) for i in range(10)]}
    md, s = analyze_g13(runs, g)
    assert s["key/f0/prefix_intact_rate"] is None and s["random/f0/prefix_intact_rate"] == pytest.approx(0.6)
    assert s["gate/full_rerun_identical_trace_rate"] is None
    assert "| key-f0 | key | 0 | 10 | 0.0 [0.0, 27.8] | — |" in md and "token ids were missing" in md


# ----------------------------------------------------------------------------- G14 (E013): image cutoff on MathVerse

G14 = {"full": "full", "by_frac": {0.0: "img-f0", 0.25: "img-f25", 0.5: "img-f50", 0.75: "img-f75"},
       "vo_f0": "vo-img-f0", "late_frac": 0.5, "front_early_min": 0.2, "front_late_max": 0.05,
       "spread_late_min": 0.1, "vo_followup_below": 0.2, "noise_flag_above": 0.05, "numeric_rel_tol": 0.01}


def _g14_runs(f0, f50, n=100, full_changed=0, vo=None):
    def rm(name, frac, k, arm="vd"):
        return [_row(f"i{i}", name, True, "X" if i < k else "A", kind="region_mask", arm=arm, mask_from_frac=frac,
                     mask_from_step=4, ref_answer="A", prefix_match=True) for i in range(n)]
    runs = {"vd/full": [_row(f"i{i}", "full", True, "X" if i < full_changed else "A", kind="full", arm="vd",
                             ref_answer="A", prefix_match=True) for i in range(n)],
            "vd/img-f0": rm("img-f0", 0.0, f0), "vd/img-f50": rm("img-f50", 0.5, f50)}
    if vo is not None:
        runs["vo/vo-img-f0"] = rm("vo-img-f0", 0.0, vo, arm="vo")
    return runs


@pytest.mark.parametrize("f0,f50,verdict,needs_vo", [
    (21, 4, "front_loaded", False),
    (20, 4, "intermediate", False),      # exactly 20 %: not > 20 %, and not < 20 % either
    (19, 4, "intermediate", True),
    (30, 5, "intermediate", False),      # exactly 5 %: not < 5 %
    (30, 10, "intermediate", False),     # exactly 10 %: not > 10 %
    (30, 11, "spread", False),
    (10, 11, "spread", True),
])
def test_g14_rule_boundaries(f0, f50, verdict, needs_vo):
    from cuekeep.eval.gate_analysis import analyze_g14
    s = analyze_g14(_g14_runs(f0, f50), G14)[1]
    assert s["gate/verdict"] == verdict and s["gate/needs_vo_f0"] is needs_vo and s["gate/pass"] is (not needs_vo)
    assert s["gate/changed_at_0"] == pytest.approx(f0 / 100) and s["gate/changed_at_0.5"] == pytest.approx(f50 / 100)


def test_g14_noise_flag_vo_followup_and_incomplete():
    from cuekeep.eval.gate_analysis import analyze_g14
    s = analyze_g14(_g14_runs(10, 0, full_changed=5, vo=40), G14)[1]
    assert s["gate/full_rerun_changed_rate"] == pytest.approx(0.05) and s["gate/flag_noise"] is False
    assert s["gate/needs_vo_f0"] and s["gate/vo_changed_at_0"] == pytest.approx(0.4)
    md, s = analyze_g14(_g14_runs(10, 0, full_changed=6), G14)
    assert s["gate/flag_noise"] is True and "--only vo-img-f0" in md and "above 5 %" in md
    md, s = analyze_g14(_g14_runs(10, 0, full_changed=6), {**G14, "noise_flag_above": 0.10})
    noise_line = next(line for line in md.splitlines() if "run-to-run noise" in line)
    assert s["gate/flag_noise"] is False and noise_line.endswith("Not above 10 %.") and "5 %" not in noise_line
    runs = _g14_runs(30, 0)
    del runs["vd/img-f50"]
    assert analyze_g14(runs, G14)[1]["gate/verdict"] == "incomplete"


def test_g14_changed_counts_caps_and_numeric_tolerance():
    from cuekeep.eval.gate_analysis import analyze_g14, same_answer
    assert same_answer(2.0, 2.01) and same_answer("2.0", 2) and not same_answer(2.0, 2.03)
    assert same_answer(" B", "b") and not same_answer("B", "C")
    assert same_answer(None, None) and not same_answer(None, "A") and not same_answer(0.0, None)
    assert same_answer(1000.0, 1009.0) and not same_answer(1000.0, 1011.0)       # 1 % relative from 1 up
    assert same_answer(0.001, 0.009) and not same_answer(0.001, 0.0111)         # 0.01 absolute below 1
    runs = _g14_runs(0, 0, n=10)
    runs["vd/img-f0"][0].update(extracted_answer=None, hit_cap=True)               # capped: changed
    runs["vd/img-f0"][1].update(extracted_answer="A", hit_cap=True)                # capped with the same answer: changed
    runs["vd/img-f0"][2].update(extracted_answer=7.001, ref_answer=7.0)            # same value: not changed
    s = analyze_g14(runs, G14)[1]
    assert s["img-f0/changed_rate"] == pytest.approx(0.2) and s["img-f0/changed_rate_not_capped"] == 0.0
    assert s["img-f0/hit_cap_rate"] == pytest.approx(0.2)


def test_repeated_ngram_share():
    from cuekeep.eval.gate_analysis import repeated_ngram_share
    assert repeated_ngram_share(list(range(2000))) == 0.0                          # nothing repeats
    loop = [1, 2, 3, 4, 5] * 400                                                    # period 5
    assert repeated_ngram_share(loop) == pytest.approx((993 - 5) / 993)
    assert repeated_ngram_share([7] * 3) != repeated_ngram_share([7] * 3)           # too short: nan
    mixed = list(range(10_000, 10_500)) + [1, 2, 3] * 200                           # the window's last 600 tokens loop
    assert 0.55 < repeated_ngram_share(mixed) < 0.65


def test_loop_check_reads_saved_token_ids(tmp_path):
    from cuekeep.eval.gate_analysis import loop_check
    from cuekeep.tracking.records import append_jsonl, append_jsonl_gz
    d = tmp_path / "fastv33"
    d.mkdir()
    traces = {"a": ([9, 8, 7] * 400, True), "b": (list(range(1500)), True), "c": (list(range(1200)), False),
              "d": (list(range(50)), False)}
    for i, (t, cap) in traces.items():
        append_jsonl_gz(d / "tokens.jsonl.gz", {"id": i, "tokens": t})
        append_jsonl_gz(d / "outputs.jsonl.gz", {"id": i, "text": f"text of {i} " * 50})
        append_jsonl(d / "results.jsonl", _row(i, "fastv33", False, None, hit_cap=cap, output_tokens=len(t)))
    missing = tmp_path / "no-tokens"
    missing.mkdir()
    md, out, details = loop_check({"G11 vd/fastv33": d, "G11 vd/dstp": missing},
                                  {"loop_ngram": 8, "loop_window": 1000, "loop_share_min": 0.5})
    assert out["loops/G11 vd/fastv33/n_capped"] == 2 and out["loops/G11 vd/fastv33/n_loop"] == 1
    assert out["loops/G11 vd/fastv33/median_share_finished"] == 0.0               # c only, because d is shorter than the window
    assert out["loops/missing_token_ids"] == ["G11 vd/dstp"] and "G11 vd/dstp" in "\n".join(md)
    assert {x["id"]: x["loop"] for x in details} == {"a": True, "b": False}
    assert all(len(x["tail"]) <= 300 and x["tail"].endswith("text of " + x["id"] + " ") for x in details)


def test_whole_image_region_policy():
    from types import SimpleNamespace

    from cuekeep.conditions.runner import build_policy, resolve_condition
    span = SimpleNamespace(start=5, end=25, grid_h=4, grid_w=5, num_tokens=20)
    spec = resolve_condition({"condition": "img-f50", "conditions": {"img-f50": {"kind": "region_mask", "region": "image",
                                                                                 "from_frac": 0.5}}})
    pol, info = build_policy(spec, {"id": "x", "mask_from_step": 7}, span, 40, None)
    assert isinstance(pol, RegionMask) and pol.positions == list(range(5, 25)) and pol.from_step == 7
    assert info["region"] == "image" and info["region_tokens"] == 20 and info["mask_from_step"] == 7
    assert pol.visible_fraction(6) == 1.0 and pol.visible_fraction(7) == 0.0
    with pytest.raises(ValueError):
        build_policy(spec, {"id": "x"}, span, 40, None)                             # no mask step
    with pytest.raises(ValueError):
        resolve_condition({"condition": "c", "conditions": {"c": {"kind": "region_mask", "region": "everything"}}})


def test_g14_forced_readout_2x2_rule_and_reading():
    from cuekeep.eval.gate_analysis import analyze_g14

    def rm(name, frac, finished_changed, forced_same, forced_changed, n=100):
        rows = []
        for i in range(n):
            r = _row(f"i{i}", name, True, "A", kind="region_mask", arm="vd", mask_from_frac=frac, mask_from_step=4,
                     ref_answer="A", prefix_match=True, forced=False)
            if i < finished_changed:
                r["extracted_answer"] = "X"
            elif i < finished_changed + forced_same + forced_changed:
                same = i < finished_changed + forced_same
                r.update(hit_cap=True, extracted_answer=None, forced=True, forced_parsed=True, forced_hit_budget=False,
                         forced_answer="A" if same else "X", forced_correct=same)
            rows.append(r)
        return rows

    # img-f0: 25 finished with another answer and 5 capped whose forced answer differs, so 30 % on both readouts.
    # img-f50: 2 finished and changed, and 10 capped whose forced answer is full's, so the primary readout is 12 %
    # (spread) and the forced one 2 % (front loaded): the pre-registered "failure to conclude" reading.
    runs = {"vd/full": [_row(f"i{i}", "full", True, "A", kind="full", arm="vd", ref_answer="A", prefix_match=True,
                             forced=False) for i in range(100)],
            "vd/img-f0": rm("img-f0", 0.0, finished_changed=25, forced_same=0, forced_changed=5),     # 30 % / 30 %
            "vd/img-f50": rm("img-f50", 0.5, finished_changed=2, forced_same=10, forced_changed=0)}   # 12 % / 2 %
    md, s = analyze_g14(runs, G14)
    assert s["gate/verdict"] == "spread" and s["forced/verdict"] == "front_loaded"
    assert s["forced/reading"] == "late_dependence_is_failure_to_conclude" and "failure to conclude" in md
    assert (s["forced/img-f50/finished_same"], s["forced/img-f50/finished_changed"],
            s["forced/img-f50/forced_same"], s["forced/img-f50/forced_changed"]) == (88, 2, 10, 0)
    assert s["forced/img-f0/changed_rate"] == pytest.approx(0.30) and s["forced/img-f50/changed_rate"] == pytest.approx(0.02)
    assert s["forced/img-f50/parsed_rate"] == 1.0 and s["gate/changed_at_0.5"] == pytest.approx(0.12)
    # without forced fields (no amendment) there is no secondary block
    runs = _g14_runs(30, 12)
    assert not any(k.startswith("forced/") for k in analyze_g14(runs, G14)[1])


def test_score_mathverse_labelled_units_and_latex_golds():
    """Gold forms that version 1 marked wrong even when the model answered with the gold value."""
    from cuekeep.eval.scoring import score_mathverse

    area, circle = "Area $=113.1 \\mathrm{~cm}^{2}$", "Area $=121 \\pi \\mathrm{cm}^{2}$"
    surd = "$\\frac{-2 \\sqrt{13}}{13}$"
    cases = [
        ("\\boxed{113.1}", area, True), ("The area is 113.1 cm^2.", area, True), ("\\boxed{114.5}", area, False),
        ("\\boxed{2}", area, False),                                   # the exponent in cm^2 is not an answer
        ("**Final Answer:** $121\\pi$", circle, True), ("\\boxed{121}", circle, False),
        ("\\boxed{-\\frac{2\\sqrt{13}}{13}}", surd, True), ("\\boxed{\\frac{2\\sqrt{13}}{13}}", surd, False),
        ("\\boxed{58}", "$h=58$", True), ("\\boxed{x = 0}", "$x=0$", True), ("\\boxed{y = 0}", "$x=0$", False),
        ("\\boxed{4\\sqrt{6}}", "4\\sqrt{6}", True), ("\\boxed{6}", "4\\sqrt{6}", False),
        ("\\boxed{315}", "315^\\circT", True), ("So the point is (0,0).", "(0,0)", True),
        ("\\boxed{(3,1)}", "(1,3)", False), ("\\boxed{-5}", "5", False), ("\\boxed{2x+1}", "x+1", False),
        ("\\boxed{x^2+(y+4)^2=4^2}", "x^2+(y+4)^2=4^2", True), ("\\boxed{16}", "x^2+(y+4)^2=4^2", False),
        ("\\boxed{(x-1)^2+y^2=16}", "x^2+(y+4)^2=4^2", False),
        ("\\boxed{9^{99999}}", "7", False), ("\\boxed{\\frac{1}{0}}", "7", False),
    ]
    for text, gold, want in cases:
        assert score_mathverse("</think> " + text, gold, "free-form")["correct"] is want, (text, gold)


def test_score_mathverse_other_forms_of_the_gold():
    """A polynomial written another way, and a domain and range without their labels. Version 2 failed both."""
    from cuekeep.eval.scoring import score_mathverse

    vertex, both = "f(x)=-(x+1)^2+2", "domain: (-\\infty, 1] and range: [0, \\infty)"
    cases = [
        ("\\boxed{-x^2 - 2x + 1}", vertex, True), ("$f(x) = -x^2-2x+1$", vertex, True),
        ("\\boxed{-x^2 - 2x + 3}", vertex, False), ("\\boxed{-t^2 - 2t + 1}", vertex, False),
        ("\\boxed{x^2-1}", "(x-1)(x+1)", True), ("\\boxed{x^2+1}", "(x+1)^2", False),
        ("\\boxed{0.5x+1}", "\\frac{x}{2}+1", True), ("\\boxed{2ab+b^2+a^2}", "(a+b)^2", True),
        ("\\boxed{\\sqrt{2}x+\\sqrt{2}}", "\\sqrt{2}(x+1)", True),
        ("\\boxed{\\frac{ab}{2}}", "\\frac{1}{2}ab", True), ("\\boxed{x\\sqrt{3}}", "\\sqrt{3}x", True),
        ("\\boxed{y = -x^2-2x+1}", "y=-(x+1)^2+2", True),
        ("\\boxed{no}", "on", False), ("\\boxed{BA}", "AB", False), ("\\boxed{x_1+1}", "x+1", False),
        ("\\boxed{odd+1}", "dod+1", False), ("\\boxed{x^y}", "x^2", False),
        ("\\boxed{((a+b+c+d+f+g)^8)^8}", "a+b+c+d+f+g", False), ("\\boxed{x^{99999}}", "x^2", False),
        ("\\boxed{(-\\infty, 1], [0, \\infty)}", both, True),
        ("\\boxed{(-\\infty, 1] and [0, \\infty)}", both, True),
        ("\\boxed{Range: [0, \\infty), Domain: (-\\infty, 1]}", both, True),
        ("\\boxed{[0, \\infty), (-\\infty, 1]}", both, False), ("\\boxed{(-\\infty, 1]}", both, False),
        ("\\boxed{(-\\infty, 1), [0, \\infty)}", both, False),
        ("\\boxed{not (-\\infty, 1], [0, \\infty)}", both, False),
    ]
    for text, gold, want in cases:
        assert score_mathverse("</think> " + text, gold, "free-form")["correct"] is want, (text, gold)


def test_score_mathverse_stray_capital_letters():
    """A capital that nothing marks as the choice counts only where the answer closes with it. Version 2
    read the article, a listed choice or a point of the diagram as the answer."""
    from cuekeep.eval.scoring import score_mathverse

    listed = "The choices are:\n\n- A: 5.13\n- B: 5.46\n- C: 15.96\n- D: 43.86\n\nThen $x = 15 \\cdot 0.577$"
    nothing = [
        "Assume the usual setup.\n- Line $AB$ is parallel to $CD$.\n- A transversal intersects $AB$ at point",
        "We label it.\n\nA right triangle has a side of",
        listed,
        "**∠ABC = 47°** is the angle at point B between AB and BC.\n\nSo:\n$$\n\\angle ABC = 47^\\circ\n$$",
        "So the line passes through point C",
        "The choices are:\n\nA. 5.13\nB. 5.46\n\nNone of these matches so far, and",
        "Then $DE \\parallel BC$, where D and E lie on the sides.\n\nThis is a standard setup in geometry",
    ]
    for text in nothing:
        r = score_mathverse("</think> " + text, "A" if "transversal" in text else "B", "multi-choice")
        assert r["pred"] is None and r["correct"] is False, text
    chosen = [
        ("The graph is symmetric, so it is\n\n**B: Even**", "B"),
        ("So B is correct.", "B"), ("A is correct.", "A"), ("The one that fits is A.", "A"),
        ("**C**\n\nbecause the angle is acute.", "C"),
        ("$$\\boxed{8}$$\n\nwhich is:\n\n**D**", "D"),
        ("Comparing with the list, we should choose A instead", "A"),
        ("Conclusion:\n\n**B. 5.46**\n\nThis matches the diagram.", "B"),
    ]
    for text, gold in chosen:
        assert score_mathverse("</think> " + text, gold, "multi-choice")["correct"], text


def test_load_rows_rescores_from_saved_outputs(tmp_path):
    """A run scored by an older scorer is judged again when its outputs are there, and left alone when not."""
    import json

    from cuekeep.eval.gate_analysis import load_rows
    from cuekeep.tracking.records import append_jsonl, append_jsonl_gz

    gold = "Area $=113.1 \\mathrm{~cm}^{2}$"
    row = {"id": "a", "dataset": "mathverse", "arm": "vd", "question_type": "free-form", "gold": gold,
           "correct": False, "extracted_answer": 2.0, "ref_answer": 2.0}
    source = tmp_path / "runs" / "E000-ref" / "full"
    run = tmp_path / "runs" / "E001-x" / "masked"
    for d in (source, run):
        d.mkdir(parents=True)
    append_jsonl(run / "results.jsonl", row)
    assert load_rows(run)[0]["correct"] is False                   # no outputs: the stored verdict stays

    append_jsonl_gz(run / "outputs.jsonl.gz", {"id": "a", "text": "</think> \\boxed{113.1}"})
    got = load_rows(run)[0]
    assert got["correct"] is True and got["correct_at_run"] is False
    assert got["extracted_answer"] == 2.0 and got["ref_answer"] == 2.0      # reference outputs missing: both kept

    (run / "run_config.json").write_text(json.dumps({"config": {"source_runs": {"vd": "runs/E000-ref/full"}}}))
    append_jsonl_gz(source / "outputs.jsonl.gz", {"id": "a", "text": "</think> \\boxed{113.1 cm^2}"})
    got = load_rows(run)[0]
    assert got["extracted_answer"] == 113.1 and got["ref_answer"] == 113.1
