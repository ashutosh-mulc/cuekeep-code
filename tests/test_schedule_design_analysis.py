"""E025 amendment 3 (D1) and G31 (E031): the analyses on synthetic runs with known answers. The rows carry the field
names that cuekeep.conditions.runner writes."""
import json

import pytest

from cuekeep.eval import gate_analysis
from cuekeep.eval.schedule_analysis import by_thirds, d1_label, read_d1
from cuekeep.eval.schedule_design_analysis import d2_label, d3_label
from cuekeep.tracking import REPO_ROOT, load_config

SHARE = 0.42      # the schedule's mean visible share, and so the budget of the matched arms and the small image


def rows(right, n=300, share=1.0, tokens=2000, **fields):
    """The first `right` problems are right. The runner writes masked_calls on every row."""
    return [{"id": f"p{i}", "correct": i < right, "output_tokens": tokens, "hit_cap": False,
             "visible_visual_frac": share, "masked_calls": 0, "visual_tokens": 255, **fields} for i in range(n)]


def full(right, n=300):
    return rows(right, n, kind="full")


def sched(right, n=300, share=SHARE, tokens=2000, opening=256):
    return rows(right, n, share, tokens, kind="fastv", pruned_from_step=opening, kept_tokens=85,
                masked_calls=34 * max(tokens - opening, 0))


def matched(right, n=300, share=SHARE):
    return rows(right, n, share, kind="fastv", kept_tokens=107, masked_calls=34 * 2000)


def prompt(right, n=300, share=SHARE):
    return rows(right, n, share, kind="fastv", kept_tokens=107, masked_calls=34 * 1999, pruned_from_step=0)


def dropped(right, n=300, tokens=2000, opening=256, share=0.13):
    return rows(right, n, share, tokens, kind="region_mask", region="image", mask_from_step=opening,
                masked_calls=36 * max(tokens - opening, 0))


def small(right, n=300, share=SHARE):
    return rows(right, n, share, kind="downsample", visual_tokens=107, full_visual_tokens=255)


def with_first(run, **fields):
    """The run with the first row changed."""
    return [{**run[0], **fields}, *run[1:]]


def g26_gate():
    return load_config(next((REPO_ROOT / "experiments").glob("E025-*")) / "config.gate.yaml", [])["gate"]


def g26(s, m, p, **other):
    runs = {"full": full(200), "fastv33": matched(130), "dstp": matched(140), "sched256": s, "fastv-matched": m,
            "prompt-matched": p, **other}
    return gate_analysis.ANALYZERS["G26"]({f"vd/{k}": v for k, v in runs.items() if v is not None}, g26_gate(), dirs={})


# ----------------------------------------------------------------------------- D1

@pytest.mark.parametrize("a,b,c,label", [
    (True, True, True, "opening"), (True, True, False, "opening"),
    (True, False, True, "prompt"), (False, True, True, "prompt"), (False, False, True, "prompt"),
    (True, False, False, "not_separated"),
    (False, True, False, "no_effect_shown"), (False, False, False, "no_effect_shown")])
def test_d1_first_line_that_applies(a, b, c, label):
    assert d1_label(a, b, c) == label


# Right answers of sched256, fastv-matched and prompt-matched out of 300. The rows are nested, so a gap of 6 or more
# is shown and a gap of 5 or less is not. (A not shown with B and C shown cannot arise from paired rows like these.)
@pytest.mark.parametrize("s,m,p,seen,label", [
    (180, 130, 150, (True, True, True), "opening"),
    (180, 130, 133, (True, True, False), "opening"),
    (180, 130, 178, (True, False, True), "prompt"),
    (132, 130, 160, (False, False, True), "prompt"),
    (140, 130, 135, (True, False, False), "not_separated"),
    (150, 148, 120, (False, True, False), "no_effect_shown"),
    (131, 130, 130, (False, False, False), "no_effect_shown")])
def test_d1_from_rows(s, m, p, seen, label):
    d1 = read_d1(sched(s), matched(m), prompt(p), 8192, 0.01)
    assert tuple(d1["shown"][k] for k in "ABC") == seen and d1["label"] == label


def test_d1_is_not_read_when_incomplete_or_unmatched():
    assert read_d1(None, None, None, 8192, 0.01, complete=False)["label"] == "not_read"
    assert read_d1(sched(180, share=0.45), matched(130), prompt(150), 8192, 0.01)["label"] == "not_read"


@pytest.mark.parametrize("share, read", [(1.0, False), (0.60, False), (0.30, False), (0.435, False), (0.425, True), (0.415, True)])
def test_d1_needs_the_prompt_matched_budget_too(share, read):
    d1 = read_d1(sched(180), matched(130), prompt(178, share=share), 8192, 0.01)
    assert (d1["label"] == "prompt") if read else (d1["label"] == "not_read" and "unpruned prompt" in d1["why"])
    _, out = g26(sched(180), matched(130), prompt(178, share=share))
    assert out["gate/verdict"] == "schedule_wins" and out["gate/d1"] == d1["label"]      # G26 itself does not change


def test_d1_says_when_the_schedule_loses():
    text, out = g26(sched(120), matched(160), prompt(158))
    assert out["gate/verdict"] == "schedule_loses" and out["gate/d1"] == "no_effect_shown"
    assert "A is a loss here" in text and "A is a loss here" not in g26(sched(180), matched(130), prompt(150))[0]


def test_thirds_follow_the_full_runs_trace_length_with_ties_by_id():
    f = [{**r, "output_tokens": 100 + (i % 3)} for i, r in enumerate(full(9, 9))]
    f[0]["output_tokens"] = 500                                  # p0 moves to the longest third
    s, m = sched(9, 9), [{**r, "correct": r["id"] not in ("p0", "p2", "p5")} for r in matched(9, 9)]
    got = by_thirds(f, s, m, 8192)
    assert [t["n"] for t in got] == [3, 3, 3] and [t["tokens"] for t in got] == [[100, 101], [101, 102], [102, 500]]
    # by length then id: p3 p6 p1 | p4 p7 p2 | p5 p8 p0
    assert [round(t["points"]) for t in got] == [0, 33, 67]
    assert got[0]["share_sched"] == pytest.approx(SHARE) and got[0]["share_matched"] == pytest.approx(SHARE)
    assert [t["n"] for t in by_thirds(full(9, 10), sched(9, 10), matched(9, 10), 8192)] == [3, 3, 4]


def test_g26_reports_amendment_3_and_keeps_its_verdict():
    md, out = g26(sched(180), matched(130), prompt(150))
    assert out["gate/verdict"] == "schedule_wins" and out["gate/pass"]
    assert out["gate/opening_beats_prompt_only"] == "win" and out["gate/d1"] == "opening"
    assert out["prompt-matched/points"] == pytest.approx(100 * 20 / 300)                        # contrast C
    assert out["thirds/1/n"] == out["thirds/3/n"] == 100 and "by thirds" in md
    assert md.index("**Verdict: schedule_wins**") < md.index("D1 (E025 amendment 3): opening") and md.endswith("|\n")

    out = g26(sched(180), matched(130), prompt(178))[1]           # the unpruned prompt does nearly as well
    assert out["gate/verdict"] == "schedule_wins" and out["gate/opening_beats_prompt_only"] == "unresolved"
    assert out["gate/d1"] == "prompt"

    out = g26(sched(132), matched(130), prompt(160))[1]           # D1 reads C even when the schedule does not win
    assert out["gate/verdict"] == "unresolved" and not out["gate/pass"] and out["gate/d1"] == "prompt"
    assert out["gate/opening_beats_prompt_only"] == "not_tested"


def test_g26_does_not_read_d1_when_incomplete_or_over_budget():
    md, out = g26(sched(180), matched(130), prompt(150), dstp=None)
    assert out["gate/verdict"] == "incomplete" and out["gate/d1"] == "not_read" and "thirds/1/n" not in out
    md, out = g26(sched(180), None, prompt(150))
    assert out["gate/verdict"] == "incomplete" and out["gate/d1"] == "not_read"
    md, out = g26(sched(180, share=0.45), matched(130), prompt(150))
    assert out["gate/verdict"] == "budget_mismatch" and out["gate/d1"] == "not_read" and "not matched" in md


# ----------------------------------------------------------------------------- D2 and D3 labels

def _c(lo, hi, p):
    return {"lo": lo, "hi": hi, "p": p}


WIN, LOSS, OPEN = _c(1, 9, 0.01), _c(-9, -1, 0.01), _c(-3, 5, 0.6)


def test_labels():
    assert [d2_label(c) for c in (WIN, LOSS, OPEN, _c(1, 9, 0.06))] == ["keep_third", "drop_it", "neither", "neither"]
    assert d3_label(OPEN, 0.1, 0.9, 0.01) == "not_shown"
    # method wins: only a small image that saw less can explain it away
    assert d3_label(WIN, 0.41, 0.42, 0.01) == "method_over_small"                        # exactly the tolerance
    assert d3_label(WIN, 0.4099, 0.42, 0.01) == "budget_mismatch"
    assert d3_label(WIN, 0.60, 0.42, 0.01) == "method_over_small"
    # the small image wins: only its seeing more can explain that away
    assert d3_label(LOSS, 0.43, 0.42, 0.01) == "small_over_method"
    assert d3_label(LOSS, 0.4301, 0.42, 0.01) == "budget_mismatch"
    assert d3_label(LOSS, 0.20, 0.42, 0.01) == "small_over_method"


# ----------------------------------------------------------------------------- G31

REF_ROLES = {"full": "full", "sched": "sched256", "matched": "fastv-matched", "prompt": "prompt-matched"}


def write_run(folder, run, status="ok"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(json.dumps({"status": status}))
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run))


def e031_gate():
    return load_config(next((REPO_ROOT / "experiments").glob("E031-*")) / "config.gate.yaml", [])["gate"]


def g31(tmp_path, s=180, m=130, p=150, drop=130, sm=130, sm_share=SHARE, refs=None, arms=None, status=None, gate=None):
    """G31 on E025 reference runs written to tmp_path and on the E031 arms. `refs` and `arms` replace runs (None
    leaves one out) and `status` sets the status of a reference run. D1 is "opening" with the defaults."""
    reference = {"full": full(200), "sched256": sched(s), "fastv-matched": matched(m), "prompt-matched": prompt(p),
                 **(refs or {})}
    for name, run in reference.items():
        if run is not None:
            write_run(tmp_path / name, run, (status or {}).get(name, "ok"))
    g = {**e031_gate(), "reference": {role: str(tmp_path / name) for role, name in REF_ROLES.items()}, **(gate or {})}
    runs = {"q-drop256": dropped(drop), "q-small": small(sm, share=sm_share),
            "g-sched256": sched(60, 100), "g-drop256": dropped(30, 100), "g-small": small(40, 100), **(arms or {})}
    return gate_analysis.ANALYZERS["G31"]({f"vd/{k}": v for k, v in runs.items() if v is not None}, g, dirs={})


def test_g31_reads_a_complete_experiment(tmp_path):
    md, out = g31(tmp_path)
    assert out["gate/complete"] and out["gate/pass"] and out["gate/verdict"] == "readable"
    assert (out["gate/d1"], out["gate/d2"], out["gate/d3"]) == ("opening", "keep_third", "method_over_small")
    assert out["gate/method"] == "sched256" and out["gate/share_gap"] == pytest.approx(0)
    assert out["sched256-q-drop256/points"] == pytest.approx(100 * 50 / 300)
    assert (out["reported/glm_d2"], out["reported/glm_d3"]) == ("keep_third", "method_over_small")
    assert out["q-drop256/over_opening"] == 1 and out["q-small/share"] == pytest.approx(SHARE)
    assert out["full/accuracy"] == pytest.approx(200 / 300) and out["prompt-matched/finished"] == 1
    assert "traces over 256 tokens" in md and "**Verdict: readable**" in md


@pytest.mark.parametrize("drop,d2", [(130, "keep_third"), (230, "drop_it"), (178, "neither")])
def test_g31_d2(tmp_path, drop, d2):
    md, out = g31(tmp_path, drop=drop)
    assert out["gate/d2"] == d2 and out["gate/pass"]                 # a finding, never a pass condition
    if d2 == "neither":
        assert "stays with the third" in md and "+0.7 points" in md


@pytest.mark.parametrize("sm,share,d3", [
    (130, SHARE, "method_over_small"), (130, 0.40, "budget_mismatch"), (130, 0.41, "method_over_small"),
    (130, 0.50, "method_over_small"), (210, SHARE, "small_over_method"), (210, 0.45, "budget_mismatch"),
    (210, 0.43, "small_over_method"), (210, 0.30, "small_over_method"), (178, SHARE, "not_shown"),
    (178, 0.30, "not_shown")])
def test_g31_d3_and_the_budget_guard(tmp_path, sm, share, d3):
    out = g31(tmp_path, sm=sm, sm_share=share)[1]
    assert out["gate/d3"] == d3 and out["gate/pass"]


def test_g31_d1_picks_the_method(tmp_path):
    # D1 "prompt": the method is prompt-matched, and the guard uses its share (0.412, so at least 0.402 for q-small)
    # and not the schedule's (0.42, at least 0.41)
    md, out = g31(tmp_path / "prompt", p=178, sm_share=0.403, refs={"prompt-matched": prompt(178, share=0.412)})
    assert (out["gate/d1"], out["gate/method"], out["gate/d3"]) == ("prompt", "prompt-matched", "method_over_small")
    out = g31(tmp_path / "separate", s=140, p=135, sm=110)[1]
    assert (out["gate/d1"], out["gate/method"], out["gate/d3"]) == ("not_separated", "sched256", "method_over_small")


@pytest.mark.parametrize("kwargs,d1,d3", [
    (dict(s=131, m=130, p=130, drop=60), "no_effect_shown", "no_method"),
    (dict(refs={"fastv-matched": matched(130, share=0.39)}), "not_read", "not_read")])
def test_g31_without_a_method_still_prints_both_contrasts(tmp_path, kwargs, d1, d3):
    md, out = g31(tmp_path, **kwargs)
    assert (out["gate/d1"], out["gate/d3"], out["gate/method"]) == (d1, d3, None)
    assert out["gate/pass"] and out["gate/d2"] == "keep_third"
    assert "sched256-q-small/points" in out and "prompt-matched-q-small/points" in out
    assert "| sched256 minus q-small |" in md and "| prompt-matched minus q-small |" in md


def assert_incomplete(md, out, reason):
    assert not out["gate/complete"] and not out["gate/pass"] and out["gate/verdict"] == "incomplete"
    assert out["gate/d2"] == "not_read" and out["gate/d3"] == "not_read"
    assert reason in md.split("Incomplete: ")[1]


@pytest.mark.parametrize("kwargs,reason", [
    (dict(refs={"full": None}), "reference full (no results"),
    (dict(refs={"sched256": None}), "reference sched256 (no results"),
    (dict(status={"fastv-matched": "running"}), "has not finished, status running"),
    (dict(status={"prompt-matched": "failed"}), "has not finished, status failed"),
    (dict(refs={"full": full(200, 299)}), "reference full (299/300"),
    (dict(refs={"prompt-matched": with_first(prompt(150), id="other")}), "reference prompt-matched (covers other"),
    (dict(refs={"sched256": matched(180)}), "do not all prune from one decode step"),
    (dict(refs={"sched256": with_first(sched(180), masked_calls=0)}), "nothing was hidden at some decode steps"),
    (dict(refs={"sched256": []}), "reference sched256 (0/300"),
    (dict(gate={"reference": {}}), "names no folder")])
def test_g31_needs_every_reference_run(tmp_path, kwargs, reason):
    md, out = g31(tmp_path, **kwargs)
    assert_incomplete(md, out, reason)
    assert out["gate/d1"] == "not_read"


@pytest.mark.parametrize("arm,run,reason", [
    ("q-drop256", None, "q-drop256 (missing"),
    ("q-drop256", dropped(130, 299), "q-drop256 (299/300"),
    ("q-drop256", with_first(dropped(130), id="other"), "q-drop256 (covers other"),
    ("q-drop256", with_first(dropped(130), mask_from_step=300), "mask_from_step"),
    ("q-drop256", with_first(dropped(130), region="key"), "region"),
    ("q-drop256", full(130), "region"),
    ("q-drop256", with_first(dropped(130), masked_calls=0), "masked_calls"),
    ("q-drop256", with_first(dropped(130), masked_calls=1000), "masked_calls"),
    ("q-drop256", dropped(130, tokens=200), "nothing was ever hidden"),
    ("q-small", None, "q-small (missing"),
    ("q-small", with_first(small(130), visual_tokens=255), "not made smaller"),
    ("q-small", matched(130), "full_visual_tokens")])
def test_g31_an_arm_that_did_not_do_its_intervention_never_counts(tmp_path, arm, run, reason):
    md, out = g31(tmp_path, arms={arm: run})
    assert_incomplete(md, out, reason)
    assert out["gate/d1"] == "opening"                              # E025's own reading does not need the new arms
    other = "q-small" if arm == "q-drop256" else "q-drop256"
    assert f"sched256-{arm}/points" not in out and f"sched256-{other}/points" in out


def test_g31_short_traces_need_no_mask(tmp_path):
    mixed = dropped(130)
    mixed[0] = dropped(1, 1, tokens=256)[0]                          # ends with the opening, so nothing was hidden
    out = g31(tmp_path, arms={"q-drop256": mixed})[1]
    assert out["gate/complete"] and out["q-drop256/over_opening"] == pytest.approx(299 / 300)


def test_g31_takes_the_opening_from_the_schedules_run(tmp_path):
    """E025's dry run prunes from step 6, so E031's dry run arms must hide from step 6 too."""
    six = dict(refs={"sched256": sched(180, opening=6)},
               arms={"q-drop256": dropped(130, opening=6), "g-sched256": sched(60, 100, opening=6),
                     "g-drop256": dropped(30, 100, opening=6)})
    md, out = g31(tmp_path / "six", **six)
    assert out["gate/complete"] and out["reported/glm_d2"] == "keep_third" and "traces over 6 tokens" in md
    md, out = g31(tmp_path / "mixed", refs={"sched256": sched(180, opening=6)})
    assert_incomplete(md, out, "from decode step 6")


@pytest.mark.parametrize("arm,run,d2,d3", [
    ("g-sched256", None, "not_read", "not_read"),
    ("g-sched256", matched(60, 100), "not_read", "not_read"),
    ("g-drop256", None, "not_read", "method_over_small"),
    ("g-drop256", with_first(dropped(30, 100), masked_calls=0), "not_read", "method_over_small"),
    ("g-small", with_first(small(40, 100), visual_tokens=255), "keep_third", "not_read"),
    ("g-small", small(40, 99), "keep_third", "not_read")])
def test_g31_glm_never_blocks(tmp_path, arm, run, d2, d3):
    md, out = g31(tmp_path, arms={arm: run})
    assert out["gate/pass"] and out["gate/verdict"] == "readable"
    assert (out["reported/glm_d2"], out["reported/glm_d3"]) == (d2, d3)
    assert f"GLM arms not used: {arm} (" in md


def test_g31_config_names_e025s_runs():
    g = e031_gate()
    assert (g["id"], g["n_problems"], g["n_dev"], g["cap"], g["share_tolerance"], g["max_budget_gap"]) == (
        "G31", 300, 100, 8192, 0.01, g26_gate()["max_budget_gap"])
    assert g["reference"] == {role: f"runs/E025-protect-the-opening-main/{name}" for role, name in REF_ROLES.items()}


@pytest.mark.integration
def test_dry_run_reaches_a_readable_verdict(tmp_path):
    """E025's dry run makes the reference runs, then E031's arms run on the tiny models and are analyzed."""
    import os
    import subprocess
    import sys
    pytest.importorskip("datasets")
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", "E031", "--root", str(tmp_path / "dry")],
                       cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800,
                       env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    a = next((tmp_path / "dry" / "runs").glob("E031-*/analysis"))
    s = json.loads((a / "summary.json").read_text())
    assert s["gate/complete"] is True and s["gate/verdict"] == "readable", (a / "analysis.md").read_text()
    assert "sched256-q-drop256/points" in s and "g-sched256-g-small/points" in s
