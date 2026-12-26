"""G29 and G30 (E029, E030): the analyses on synthetic runs with known answers, and VLMEvalKit's ChartQA score."""
import json

import pytest

from cuekeep.eval import gate_analysis
from cuekeep.eval.scoring import score_item
from cuekeep.eval.visionpulse_analysis import label_loss, label_sign, pruned_share
from cuekeep.eval.wherewhat_scoring import score_wherewhat, vlmeval_relaxed
from cuekeep.tracking import REPO_ROOT, load_config

G29 = {"id": "G29", "n_problems": 100, "start_layer": 17, "rescue_layer": 18, "vp10_max_loss_pts": 8,
       "vp5_max_loss_pts": 10,
       "none_min_loss_pts": 20,
       "paper": {"full": [77.12, 510.0], "vp10": [76.72, 422.9], "vp5": [75.16, 510.0], "fastv10": [16.28, 1485.5],
                 "fastv5": [12.88, 1207.3]}}
G30 = {"id": "G30", "n_problems": 150, "cap": 8192, "loses_ci_low_pts": 5, "keeps_ci_high_pts": 10,
       "budget_tolerance": 0.01, "alpha": 0.05,
       "layers": {"q": {"total": 36, "anchor": 17}, "g": {"total": 40, "anchor": 19}}}
VIS = 1000                                                              # image tokens per item


def rows(right, n, kind, share=None, tokens=2000, correct=None):
    """One condition's rows. `right` is a count (the first items are right) or a set of item numbers."""
    good = set(range(right)) if isinstance(right, int) else set(right)
    out = []
    for i in range(n):
        r = {"id": f"p{i}", "kind": kind, "correct": i in good if correct is None else i < correct,
             "vlmeval_correct": i in good, "output_tokens": tokens, "hit_cap": False, "think_closed": True,
             "visible_visual_frac": 1.0 if share is None else share, "visual_tokens": VIS}
        if kind == "visionpulse":
            r.update(vp_share=share, vp_steps=50, vp_keep_max=share + 0.02, masked_calls=19 * (tokens - 1), vp_mass_mean=0.04,
                     vp_start_layer=17)
        if kind == "fastv":
            r.update(kept_tokens=round(share * VIS), masked_calls=19 * (tokens - 1))
        if kind == "image_off":
            r["masked_calls"] = 19 * (tokens - 1)
        out.append(r)
    return out


def prune_prompt(arm):
    """An arm that also masks the prompt pass has one more call per layer than it has decode steps."""
    for r in arm:
        r["masked_calls"] = 19 * r["output_tokens"]
    return arm


def g29_runs(full=80, vp10=76, vp5=74, fastv10=20, fastv5=15, none=30, n=100):
    return {"q-full": rows(full, n, "full"), "q-vp10": rows(vp10, n, "visionpulse", 0.08),
            "q-vp5": rows(vp5, n, "visionpulse", 0.03), "q-none": rows(none, n, "image_off"),
            "q-fastv10": prune_prompt(rows(fastv10, n, "fastv", 0.10)),
            "q-fastv5": prune_prompt(rows(fastv5, n, "fastv", 0.05))}


def g30_runs(**right):
    """The deciding arms plus vp5. Unless stated, every pruning arm is as good as the full model and hiding the
    image costs a lot, so the gate is readable."""
    r = {"full": 100, "vp10": 100, "vp5": 100, "stepk": 100, "oncek": 100, "prefillk": 100, "none": 40, **right}
    kinds = {"full": ("full", None), "vp10": ("visionpulse", 0.08), "vp5": ("visionpulse", 0.03),
             "stepk": ("visionpulse", 0.08), "oncek": ("fastv", 0.08), "prefillk": ("fastv", 0.08),
             "none": ("image_off", None)}
    out = {f"vd/q-{a}": rows(r[a], 150, *kinds[a]) for a in kinds}
    prune_prompt(out["vd/q-prefillk"])
    return out


def run(gid, runs, g=None, dirs=None):
    return gate_analysis.ANALYZERS[gid](runs, g or (G29 if gid == "G29" else G30), dirs=dirs or {})


# ----------------------------------------------------------------------------- VLMEvalKit's ChartQA score

@pytest.mark.parametrize("gold,answer,right", [
    ("14", "14.5", True), ("14", "15", False), ("14", " 14 ", True), ("0", "0", True), ("0", "0.0001", False),
    ("50%", "0.5", True), ("50%", "50", False), ("56.6", "56.6%", False), ("Yes", "yes", True), ("Yes", "Yes.", False),
    ("14", "The answer is 14", False), ("-10", "-10.4", True), ("2019", "2019", True)])
def test_vlmeval_relaxed_follows_the_kit(gold, answer, right):
    assert vlmeval_relaxed(gold, answer) is right


def test_chartqa_rows_carry_both_scores():
    item = {"row_extra": {"dataset": "chartqa"}, "answer": "14"}
    s = score_wherewhat(item, "I read the bar.</think>\n\nThe answer is 14")
    assert s["correct"] and s["vlmeval_correct"] is False
    assert score_wherewhat(item, "I read the bar.</think>\n\n14")["vlmeval_correct"] is True
    assert score_wherewhat(item, "14")["vlmeval_correct"] is False        # thinking never closed


@pytest.mark.parametrize("answer", ["<answer>14</answer>", "<answer>It is <|begin_of_box|>14<|end_of_box|></answer>",
                                    "<answer><|begin_of_box|>14<|end_of_box|></answer>"])
def test_glm_answer_markup_is_read_as_glm_means_it(answer):
    item = {"id": "x", "row_extra": {"dataset": "chartqa", "answer_format": "glm"}, "answer": "14"}
    assert score_item(item, f"<think>a bar</think>\n{answer}")["vlmeval_correct"] is True


def test_a_box_from_another_model_is_scored_as_the_kit_scores_it():
    item = {"id": "x", "row_extra": {"dataset": "chartqa"}, "answer": "14"}
    s = score_item(item, "a bar</think>\n\n\\boxed{14}")
    assert s["correct"] and s["vlmeval_correct"] is False


# ----------------------------------------------------------------------------- G29

def test_g29_passes_on_the_papers_shape_and_reads_the_kits_score():
    runs = g29_runs()
    for r in runs["q-vp10"]:
        r["correct"] = False                                              # the repo's own score must not decide
    md, out = run("G29", runs)
    assert out["gate/complete"] and out["gate/pass"] and out["gate/verdict"] == "replicates"
    assert out["q-full-q-vp10/points"] == pytest.approx(4.0)
    assert out["q-vp10/vlmeval_accuracy"] == pytest.approx(0.76) and "76.72" in md and "missing" in md


@pytest.mark.parametrize("change,key,verdict", [
    (dict(vp10=71), "gate/c1_vp10_close_to_full", "does_not_replicate"),
    (dict(vp5=69), "gate/c2_vp5_close_to_full", "does_not_replicate"),
    (dict(none=61), "gate/c3_image_matters", "uninformative")])
def test_g29_each_check_can_fail_alone(change, key, verdict):
    _, out = run("G29", g29_runs(**change))
    checks = {k: v for k, v in out.items() if k.startswith("gate/c") and k != "gate/complete"}
    assert len(checks) == 3 and [k for k, v in checks.items() if not v] == [key]
    assert out["gate/verdict"] == verdict and not out["gate/pass"]


def test_g29_a_loss_reads_as_not_replicating_even_when_the_image_hardly_matters():
    assert run("G29", g29_runs(vp10=60, none=75))[1]["gate/verdict"] == "does_not_replicate"


def test_g29_boundaries_count_as_met():
    _, out = run("G29", g29_runs(full=80, vp10=72, vp5=70, none=60))
    assert out["gate/pass"]


def test_g29_fastv_decides_nothing():
    runs = g29_runs(fastv10=80, fastv5=80)                                # our FastV does not collapse at all
    md, out = run("G29", runs)
    assert out["gate/pass"] and out["q-vp10-q-fastv10/points"] == pytest.approx(-4.0) and "decide nothing" in md
    del runs["q-fastv10"]
    md, out = run("G29", runs)
    assert out["gate/pass"] and "q-fastv10 (missing)" in md


def test_g29_says_when_it_is_the_rescue_run():
    md, out = run("G29", g29_runs())
    assert out["gate/rescue"] is False and "rescue" not in md
    runs = g29_runs(vp10=60)
    for arm in ("q-vp10", "q-vp5"):
        for r in runs[arm]:
            r["vp_start_layer"] = 18
    md, out = run("G29", runs)                                            # q-none still starts at 17
    assert out["gate/verdict"] == "incomplete" and "same layer" in md


def test_g29_rescue_results_name_the_layer(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps({"condition": {"from_layer": 18}}))
    for vp10, verdict in ((76, "replicates"), (60, "does_not_replicate")):
        runs = g29_runs(vp10=vp10)
        for arm in ("q-vp10", "q-vp5"):
            for r in runs[arm]:
                r["vp_start_layer"] = 18
        md, out = run("G29", runs, dirs={"q-none": tmp_path})
        assert out["gate/rescue"] is True and out["gate/verdict"] == verdict and "layer 18" in md
        assert ("the human decides" in md) == (verdict != "replicates")
        assert "one rerun" not in md


@pytest.mark.parametrize("break_it,why", [
    (lambda r: r.pop("q-none"), "q-none (missing)"),
    (lambda r: r.update({"q-vp5": r["q-vp5"][:99]}), "q-vp5 (99/100"),
    (lambda r: r.update({"q-full": []}), "q-full (0/100"),
    (lambda r: [x.pop("vlmeval_correct") for x in r["q-full"]], "no vlmeval_correct"),
    (lambda r: [x.update(vp_share=None) for x in r["q-vp10"]], "no item has a pruned step"),
    (lambda r: [x.pop("vp_share") for x in r["q-vp10"]], "rows have no vp_share"),
    (lambda r: [x.update(masked_calls=0) for x in r["q-vp10"]], "never applied"),
    (lambda r: r["q-vp5"][3].update(masked_calls=0), "never applied"),
    (lambda r: [x.update(vp_share=1.0) for x in r["q-vp10"]], "more tokens than the budget"),
    (lambda r: r["q-vp10"][2].update(vp_share=None, masked_calls=0), "no pruned step"),
    (lambda r: r["q-vp10"][2].update(masked_calls=2), "not at every decode step"),
    (lambda r: r["q-none"][2].update(masked_calls=2), "not at every decode step"),
    (lambda r: [x.update(vp_start_layer=30) for a in ("q-vp10", "q-vp5") for x in r[a]], "same layer"),
    (lambda r: [x.update(masked_calls=0) for x in r["q-none"]], "never applied"),
    (lambda r: [x.update(id="z" + x["id"]) for x in r["q-vp10"]], "different items")])
def test_g29_never_passes_on_incomplete_runs(break_it, why):
    runs = g29_runs()
    break_it(runs)
    md, out = run("G29", runs)
    assert not out["gate/complete"] and not out["gate/pass"] and out["gate/verdict"] == "incomplete"
    assert why in md


@pytest.mark.parametrize("arm,change,why", [
    ("vd/q-vp10", dict(masked_calls=0), "never applied"), ("vd/q-stepk", dict(vp_share=1.0), "more tokens"),
    ("vd/q-oncek", dict(kept_tokens=VIS), "kept every image token"), ("vd/q-prefillk", dict(masked_calls=0), "never"),
    ("vd/q-none", dict(masked_calls=0), "never applied")])
def test_g30_an_arm_that_did_not_prune_never_counts(arm, change, why):
    runs = g30_runs()
    for r in runs[arm]:
        r.update(change)
    md, out = run("G30", runs)
    assert out["gate/verdict"] == "incomplete" and not out["gate/pass"] and why in md


def test_a_one_token_trace_needs_no_mask():
    runs = g30_runs()
    runs["vd/q-oncek"][0].update(output_tokens=1, masked_calls=0)
    runs["vd/q-none"][0].update(output_tokens=1, masked_calls=0)
    runs["vd/q-vp10"][0].update(output_tokens=1, masked_calls=0, vp_share=None)
    assert run("G30", runs)[1]["gate/complete"]


def test_g30_names_a_reported_arm_on_other_items():
    runs = g30_runs()
    for r in runs["vd/q-vp5"]:
        r["id"] = "z" + r["id"]
    md, out = run("G30", runs)
    assert out["gate/pass"] and "q-vp5 (covers other items)" in md


def test_g29_passes_only_at_the_registered_or_the_rescue_layer(tmp_path):
    for layer, complete in ((17, True), (18, True), (16, False), (30, False)):
        (tmp_path / "run_config.json").write_text(json.dumps({"condition": {"from_layer": layer}}))
        runs = g29_runs()
        for arm in ("q-vp10", "q-vp5"):
            for r in runs[arm]:
                r["vp_start_layer"] = layer
        _, out = run("G29", runs, dirs={"q-none": tmp_path})
        assert out["gate/complete"] is complete and out["gate/pass"] is complete, layer


def test_the_budget_guard_allows_for_rounding_on_large_images():
    runs = g29_runs()
    for r in runs["q-vp10"]:                                     # 270 of 2695 tokens, the most a 10 % budget keeps
        r.update(visual_tokens=2695, vp_share=round(270 / 2695, 6), vp_keep_max=0.10)
    assert run("G29", runs)[1]["gate/complete"]
    runs["q-vp10"][0]["vp_share"] = round(271 / 2695, 6)
    assert not run("G29", runs)[1]["gate/complete"]


def test_g29_names_fastv_arms_on_other_items():
    runs = g29_runs()
    for arm in ("q-fastv10", "q-fastv5"):
        for r in runs[arm]:
            r["id"] = "z" + r["id"]
    md, out = run("G29", runs)
    assert out["gate/pass"] and "q-fastv10 (covers other items)" in md


def test_g29_needs_the_item_count_in_the_gate_block():
    g = {k: v for k, v in G29.items() if k != "n_problems"}
    md, out = run("G29", g29_runs(), g)
    assert not out["gate/pass"] and out["gate/verdict"] == "incomplete" and "n_problems" in md


def test_g29_glm_arms_are_reported_and_never_decide():
    runs = g29_runs()
    runs.update({"g-full": rows(80, 100, "full"), "g-vp10": rows(10, 100, "visionpulse", 0.08)})
    md, out = run("G29", runs)
    assert out["gate/pass"] and out["g-full-g-vp10/points"] == pytest.approx(70.0) and "g-fastv10 | missing" in md


def test_g29_marks_and_names_broken_glm_arms():
    runs = g29_runs()
    runs.update({"g-full": rows(80, 100, "full"), "g-vp10": rows(70, 100, "visionpulse", 0.08),
                 "g-none": rows(20, 40, "image_off")})
    for r in runs["g-vp10"]:
        r["masked_calls"] = 0
    md, out = run("G29", runs)
    assert out["gate/pass"] and "GLM arms not used" in md and "g-none (40/100" in md
    assert "| g-vp10 (not used) |" in md and "| g-none (not used) |" in md and "| g-full |" in md
    assert "g-full-g-vp10/points" not in out


@pytest.mark.parametrize("gid,arm", [("G29", "q-none"), ("G29", "q-vp5"), ("G30", "vd/q-stepk"),
                                     ("G30", "vd/q-oncek")])
def test_an_arm_that_masked_fewer_layers_never_counts(gid, arm):
    runs = g29_runs() if gid == "G29" else g30_runs()
    for r in runs[arm]:
        r["masked_calls"] = r["output_tokens"] - 1                          # one layer of the 19
    md, out = run(gid, runs)
    assert not out["gate/complete"] and not out["gate/pass"] and "same number of layers" in md


@pytest.mark.parametrize("calls", [18 * 1999, 19 * 1999 + 1])
def test_an_item_that_masked_another_depth_never_counts(calls):
    runs = g30_runs()
    runs["vd/q-vp10"][4]["masked_calls"] = calls
    md, out = run("G30", runs)
    assert out["gate/verdict"] == "incomplete" and "differs between items or decode steps" in md


# ----------------------------------------------------------------------------- G30

@pytest.mark.parametrize("arm", ["q-oncek", "q-prefillk", "q-none", "q-stepk"])
def test_g30_arms_must_start_pruning_at_the_same_layer(tmp_path, arm):
    (tmp_path / "run_config.json").write_text(json.dumps({"condition": {"k_layer": 18}}))
    runs, dirs = g30_runs(stepk=115), {arm: tmp_path}
    if arm == "q-stepk":
        dirs = {}
        for r in runs["vd/q-stepk"]:
            r["vp_start_layer"] = 18
    md, out = run("G30", runs, dirs=dirs)
    assert out["gate/verdict"] == "incomplete" and not out["gate/pass"] and "same layer" in md


def test_g30_leaves_out_vp5_at_another_layer():
    runs = g30_runs()
    for r in runs["vd/q-vp5"]:
        r["vp_start_layer"] = 18
    md, out = run("G30", runs)
    assert out["gate/pass"] and "q-vp5 (masks other layers" in md and "q-full-q-vp5/points" not in out


def test_g30_glm_arms_at_mixed_layers_give_no_label():
    runs = g30_runs()
    for name, arm in g30_runs().items():                                    # GLM ranks and prunes at layer 19
        runs[name.replace("q-", "g-")] = [{**r, "vp_start_layer": 19} if "vp_share" in r else r for r in arm]
    md, out = run("G30", runs)
    assert out["reported/glm_q1"] == "keeps" and "do not compare" not in md
    for r in runs["vd/g-stepk"]:
        r["vp_start_layer"] = 21
    md, out = run("G30", runs)
    assert out["gate/pass"] and out["reported/glm_q1"] == out["reported/glm_q2"] == "incomplete"
    assert "GLM arms do not compare" in md and out["reported/glm_budgets_ok"] is None


def test_g30_readable_gate_and_shares():
    md, out = run("G30", g30_runs())
    assert out["gate/pass"] and out["gate/verdict"] == "readable" and out["gate/complete"] and out["gate/budgets_ok"]
    assert (out["gate/q1"], out["gate/q2"], out["gate/q3"]) == ("keeps", "unresolved", "unresolved")
    assert out["q-vp10/share"] == pytest.approx(0.08)
    assert out["q-vp10/share_all_layers"] == pytest.approx((17 + 19 * 0.08) / 36)
    assert out["q-none/share"] == 0.0 and out["q-none/share_all_layers"] == pytest.approx(17 / 36)
    assert out["q-full/share_all_layers"] == pytest.approx(1.0)
    assert out["reported/glm_q1"] == "incomplete" and "q-dstpbudget (missing)" in md


@pytest.mark.parametrize("vp10,label", [(70, "loses"), (90, "unresolved"), (100, "keeps"), (110, "keeps")])
def test_g30_q1(vp10, label):
    assert run("G30", g30_runs(vp10=vp10))[1]["gate/q1"] == label


def test_q1_checks_loses_before_keeps():
    assert label_loss({"lo": 6.0, "hi": 9.0}, G30) == "loses"
    assert label_loss({"lo": 5.0, "hi": 9.0}, G30) == "keeps"
    assert label_loss({"lo": 5.0, "hi": 10.0}, G30) == "unresolved"


def test_q2_and_q3_need_the_interval_and_the_test():
    assert label_sign({"lo": 1.0, "hi": 9.0, "p": 0.04}, 0.05) == "helps"
    assert label_sign({"lo": -9.0, "hi": -1.0, "p": 0.04}, 0.05) == "hurts"
    assert label_sign({"lo": 1.0, "hi": 9.0, "p": 0.0625}, 0.05) == "unresolved"
    assert label_sign({"lo": -1.0, "hi": 9.0, "p": 0.01}, 0.05) == "unresolved"
    # five problems gained and none lost: the interval is above 0 but the exact test is not below 0.05
    assert run("G30", g30_runs(stepk=105))[1]["gate/q2"] == "unresolved"


@pytest.mark.parametrize("change,key,label", [
    (dict(stepk=115), "gate/q2", "helps"), (dict(stepk=85), "gate/q2", "hurts"),
    (dict(oncek=115), "gate/q3", "helps"), (dict(prefillk=115), "gate/q3", "hurts")])
def test_g30_q2_and_q3(change, key, label):
    _, out = run("G30", g30_runs(**change))
    assert out[key] == label and out["gate/pass"]


def test_g30_no_room_when_hiding_the_image_costs_nothing():
    md, out = run("G30", g30_runs(none=100))
    assert out["gate/verdict"] == "no_room" and out["gate/valid"] is False and not out["gate/pass"]
    assert "not findings" in md


def test_g30_budget_mismatch():
    runs = g30_runs()
    runs["vd/q-oncek"] = rows(100, 150, "fastv", 0.10)
    md, out = run("G30", runs)
    assert out["gate/verdict"] == "budget_mismatch" and out["gate/budgets_ok"] is False and not out["gate/pass"]
    assert out["q-oncek/budget_gap"] == pytest.approx(0.02) and "above the limit" in md
    runs["vd/q-oncek"] = rows(100, 150, "fastv", 0.089)                    # 0.009 apart is inside the limit
    assert run("G30", runs)[1]["gate/pass"]


@pytest.mark.parametrize("arm", ["full", "vp10", "stepk", "oncek", "prefillk", "none"])
def test_g30_needs_every_deciding_arm(arm):
    runs = g30_runs()
    del runs[f"vd/q-{arm}"]
    md, out = run("G30", runs)
    assert not out["gate/pass"] and out["gate/verdict"] == "incomplete" and f"q-{arm} (missing)" in md
    runs = g30_runs()
    runs[f"vd/q-{arm}"] = runs[f"vd/q-{arm}"][:149]
    assert run("G30", runs)[1]["gate/verdict"] == "incomplete"


def test_g30_reported_arms_do_not_block():
    runs = g30_runs()
    del runs["vd/q-vp5"]
    assert run("G30", runs)[1]["gate/pass"]


def test_g30_a_trace_over_the_cap_is_wrong():
    runs = g30_runs()
    for r in runs["vd/q-vp10"]:
        r.update(output_tokens=9000, masked_calls=19 * 8999)
    md, out = run("G30", runs)
    assert out["q-vp10/accuracy"] == 0.0 and out["q-vp10/over_cap_rate"] == 1.0 and out["gate/q1"] == "loses"


def test_g30_reads_the_first_pruned_layer_from_the_run(tmp_path):
    """The rows name the layer for VisionPulse arms, and the run's own config names it for the others."""
    runs = g30_runs()
    runs["vd/q-dstpbudget"] = rows(90, 150, "fastv", 0.40)
    assert run("G30", runs)[1]["q-dstpbudget/share_all_layers"] == pytest.approx((2 + 34 * 0.40) / 36)
    (tmp_path / "run_config.json").write_text(json.dumps({"condition": {"from_layer": 18}}))
    for r in runs["vd/q-vp10"]:
        r["vp_start_layer"] = 18
    out = run("G30", runs, dirs={"vd/q-none": tmp_path})[1]
    assert out["q-vp10/share_all_layers"] == pytest.approx((18 + 18 * 0.08) / 36)
    assert out["q-none/share_all_layers"] == pytest.approx(18 / 36)


def test_g30_earlier_runs_are_exploratory(tmp_path):
    d = tmp_path / "dstp"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"status": "ok"}))
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(50, 300, "fastv", 0.33)))
    g = {**G30, "extra_runs": {"dstp": str(d), "full": str(tmp_path / "nowhere")}}
    md, out = run("G30", g30_runs(), g)
    assert out["gate/pass"] and out["dstp/accuracy_common"] == pytest.approx(50 / 150)
    assert out["q-vp10-dstp/points"] == pytest.approx(100 * 50 / 150) and "not found or not finished" in md


def test_pruned_share():
    assert pruned_share({"vp_share": 0.07}) == 0.07 and pruned_share({"vp_share": None}) is None
    assert pruned_share({"kind": "full"}) == 1.0 and pruned_share({"kind": "image_off"}) == 0.0
    assert pruned_share({"kind": "fastv", "kept_tokens": 25, "visual_tokens": 100}) == 0.25


# ----------------------------------------------------------------------------- the experiments' own gate blocks

@pytest.mark.parametrize("exp,gid,runs", [("E029", "G29", g29_runs), ("E030", "G30", g30_runs)])
def test_the_configs_gate_block_is_complete(exp, gid, runs):
    found = sorted((REPO_ROOT / "experiments").glob(f"{exp}-*/config.gate.yaml"))
    if not found:
        pytest.skip(f"{exp} has no config yet")
    g = load_config(found[0], [])["gate"]
    assert g["id"] == gid
    want = {"G29": G29, "G30": G30}[gid]
    for k in set(want) - {"paper"}:
        assert g.get(k) == want[k], k
    _, out = gate_analysis.ANALYZERS[gid](runs(), {**g, "extra_runs": {}}, dirs={})
    assert out["gate/complete"] and out["gate/pass"]
