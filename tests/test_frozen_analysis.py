"""E028 / G28: the labels and the registered reading order on synthetic runs, the sample, and scoring without a
thinking phase."""
import gzip
import json

import pytest

from cuekeep.eval.frozen_analysis import analyze_g28, label, solved, verdict
from cuekeep.eval.gate_analysis import ANALYZERS, load_rows
from cuekeep.eval.scoring import score_item
from cuekeep.tracking import REPO_ROOT, load_config

CFG = next((REPO_ROOT / "experiments").glob("E028-*")) / "config.gate.yaml"
G = load_config(CFG, [])["gate"]


def rows(ds, n_right, n=200, cut=0):
    """The first n_right items are right. The last `cut` hit the cap."""
    return [{"id": f"{ds}-{i}", "dataset": ds, "correct": i < n_right, "hit_cap": i >= n - cut, "output_tokens": 900,
             "think_closed": True, "visible_visual_frac": 1.0, "gold": "A", "extracted_answer": "A",
             "question_type": "multi-choice" if i % 2 else "free-form",
             **({"category": "math" if i % 2 else "coarse perception"} if ds == "mmstar" else {})} for i in range(n)]


def runs(qi_ms, qi_mv, qt_ms, qt_mv, gt=None, n=200):
    """One run per condition from each box's cost in items. MathVerse runs are keyed "vd/<condition>"."""
    out = {}
    boxes = {("qi", "mmstar"): qi_ms, ("qi", "mathverse"): qi_mv, ("qt", "mmstar"): qt_ms, ("qt", "mathverse"): qt_mv}
    if gt:
        boxes.update({("gt", "mmstar"): gt[0], ("gt", "mathverse"): gt[1]})
    for (m, b), cost in boxes.items():
        pre = "vd/" if b == "mathverse" else ""
        for v, k in (("full", 130), ("img0", 130 - cost), ("blank", 40)):
            out[f"{pre}{m}-{b}-{v}"] = rows(b, k, n)
    return out


@pytest.mark.parametrize("lo,hi,want", [(10.1, 30, "large"), (10.0, 30, "unclear"), (-4, 14.9, "small"), (-4, 15.0, "unclear"),
                                        (8, 20, "unclear"), (-20, -5, "small")])
def test_labels_use_the_whole_interval(lo, hi, want):
    assert label(lo, hi, G) == want


def test_the_approved_cutoffs_are_in_the_config():
    assert (G["large_above"], G["small_below"], G["n_items"]) == (10, 15, 200)


@pytest.mark.parametrize("costs,want", [((4, 70, 4, 80), "benchmark"), ((4, 4, 70, 80), "model"), ((4, 70, 70, 80), "either"),
                                        ((4, 4, 4, 80), "both"), ((70, 70, 4, 80), "setup"), ((4, 70, 4, 4), "setup"),
                                        ((4, 26, 4, 80), "unclear"), ((4, 70, 26, 80), "unclear")])
def test_every_registered_verdict(costs, want):
    md, out = ANALYZERS["G28"](runs(*costs), G, dirs={})
    assert out["gate/verdict"] == want and out["gate/pass"] is (want in ("benchmark", "model", "either", "both"))
    assert f"**Verdict: {want}**" in md and out["qi-mathverse/points"] == pytest.approx(costs[1] / 2)


def test_setup_is_read_before_unclear():
    lab = {("qi", "mmstar"): "unclear", ("qt", "mathverse"): "large", ("qi", "mathverse"): "unclear", ("qt", "mmstar"): "small"}
    assert verdict(lab) == "setup"


def test_missing_or_short_or_mismatched_runs_give_no_verdict():
    r = runs(4, 70, 4, 80)
    assert analyze_g28({k: v for k, v in r.items() if k != "qi-mmstar-blank"}, G)[1]["gate/verdict"] == "incomplete"
    assert analyze_g28({**r, "qt-mmstar-img0": rows("mmstar", 100, 199)}, G)[1]["gate/verdict"] == "incomplete"
    other = [{**x, "id": x["id"] + "x"} for x in rows("mmstar", 126)]
    assert analyze_g28({**r, "qt-mmstar-img0": other}, G)[1]["gate/verdict"] == "incomplete"
    assert analyze_g28({"qi-mmstar-full": r["qi-mmstar-full"]}, G)[1]["gate/verdict"] == "incomplete"


def test_glm_is_reported_and_does_not_decide():
    md, out = analyze_g28(runs(4, 70, 4, 80, gt=(70, 80)), G)
    assert out["gate/verdict"] == "benchmark" and out["gate/second_family_matches"] is False
    assert analyze_g28(runs(4, 70, 4, 80, gt=(4, 80)), G)[1]["gate/second_family_matches"] is True


def test_a_cut_off_trace_never_counts_as_solved():
    assert not solved({"correct": True, "hit_cap": True}) and solved({"correct": True, "hit_cap": False})
    r = runs(4, 70, 4, 80)
    r["qi-mmstar-img0"] = [{**x, "hit_cap": i < 60} for i, x in enumerate(r["qi-mmstar-img0"])]
    assert analyze_g28(r, G)[1]["gate/verdict"] == "setup"


def test_prompt_share_and_contrasts():
    _, out = analyze_g28(runs(4, 70, 4, 80), G)
    s = out["qi-mathverse/prompt_share"]
    assert s[0] == pytest.approx((60 - 40) / (130 - 40)) and s[1] < s[0] < s[2]
    d = out["contrast/qi-mathverse_minus_qi-mmstar"]
    assert d[0] == pytest.approx(33.0) and d[1] > 0
    assert out["contrast/qt-mathverse_minus_qi-mathverse"][0] == pytest.approx(5.0)


def test_examples_are_the_first_flips_in_sample_order(tmp_path):
    r = runs(4, 70, 4, 80)
    d = tmp_path / "qi-mathverse-img0"
    d.mkdir()
    with gzip.open(d / "outputs.jsonl.gz", "wt") as f:
        f.write(json.dumps({"id": "mathverse-60", "text": "I cannot see it. ~~~ The answer is B"}) + "\n")
    text = analyze_g28(r, G, dirs={"vd/qi-mathverse-img0": d})[1]["_files"]["examples.md"]
    part = text.split("## Qwen Instruct, mathverse")[1].split("\n## ")[0]
    assert [l for l in part.splitlines() if l.startswith("- **")] == [f"- **mathverse-{i}**, gold `A`" for i in range(60, 65)]
    assert "the first 5 of 70" in part and "the first 0 of 0" in part and "I cannot see it. ~ ~ ~" in part


# ----------------------------------------------------------------------------- scoring without a thinking phase

def _item(ds, whole, gold="B"):
    return {"id": f"{ds}-1", "answer": gold, "meta": {"question_type": "multi-choice"},
            "row_extra": {"dataset": ds, "answer_whole": whole}}


@pytest.mark.parametrize("ds", ["mathverse", "mmstar"])
def test_an_instruct_answer_is_read_without_the_think_tag(ds):
    assert score_item(_item(ds, True), "The angle is 40. The answer is B")["correct"]
    assert not score_item(_item(ds, True), "The answer is C")["correct"]
    assert not score_item(_item(ds, False), "The answer is B")["correct"]                 # thinking model, cut off
    assert score_item(_item(ds, False), "maybe C </think> The answer is B")["correct"]


def test_rescoring_a_saved_instruct_run_keeps_its_answers(tmp_path):
    row = {"id": "mathverse-1", "dataset": "mathverse", "arm": "vd", "correct": True, "gold": "B", "extracted_answer": "B",
           "question_type": "multi-choice", "hit_cap": False, "answer_whole": True}
    (tmp_path / "results.jsonl").write_text(json.dumps(row) + "\n")
    with gzip.open(tmp_path / "outputs.jsonl.gz", "wt") as f:
        f.write(json.dumps({"id": "mathverse-1", "text": "Step by step. The answer is B"}) + "\n")
    assert load_rows(tmp_path)[0]["correct"] is True


# ----------------------------------------------------------------------------- the sample

def test_mathverse_problems_are_new():
    from cuekeep.data.mathverse import select_problems
    problems = [str(i) for i in range(1, 789)]
    cfg = lambda e: load_config(next((REPO_ROOT / "experiments").glob(f"{e}-*")) / "config.gate.yaml", [])
    mine = select_problems(problems, cfg("E028")["datasets"]["mathverse"])
    used = set(select_problems(problems, cfg("E025")["dataset"])) | set(select_problems(problems, {"role": "dev", "dev_size": 150}))
    assert len(mine) == len(set(mine)) == 200 and not used & set(mine)
    with pytest.raises(ValueError, match="only"):
        select_problems(problems, {**cfg("E028")["datasets"]["mathverse"], "offset": 600})


def test_mmstar_sample_is_seeded_and_prompts_for_reasoning():
    Image = pytest.importorskip("PIL.Image")
    from cuekeep.data.mmstar import load_mmstar
    ds = [{"index": i, "question": f"q{i}\nOptions: A: x, B: y", "image": Image.new("RGB", (8, 8)), "answer": "b" if i % 2 else "A",
           "category": "math", "l2_category": "geometry"} for i in range(50)]
    a, b = load_mmstar({"n": 20, "seed": 0}, ds), load_mmstar({"n": 10, "seed": 0}, ds)
    assert [x["id"] for x in a][:10] == [x["id"] for x in b] and a[0]["question"].startswith("Please first conduct reasoning")
    assert {x["answer"] for x in a} == {"A", "B"} and a[0]["row_extra"]["dataset"] == "mmstar"
    ds[int(a[0]["id"].split("-")[1])]["answer"] = "E"
    with pytest.raises(ValueError, match="not A, B, C or D"):
        load_mmstar({"n": 20, "seed": 0}, ds)


def test_mmstar_decodes_raw_bytes_and_dict():
    from io import BytesIO

    Image = pytest.importorskip("PIL.Image")
    from cuekeep.data.mmstar import PROMPT, normalize_mmstar

    buf = BytesIO()
    Image.new("L", (8, 6), color=128).save(buf, format="PNG")
    raw = buf.getvalue()
    for img_val in (raw, {"bytes": raw, "path": None}):
        item = normalize_mmstar(
            {"index": 7, "question": "q", "image": img_val, "answer": "C"},
            PROMPT,
        )
        assert item["image"].mode == "RGB" and item["image"].size == (8, 6)


def test_the_conditions_cross_models_benchmarks_and_views():
    c = load_config(CFG, [])
    want = {f"{m}-{b}-{v}" for m in ("qi", "qt", "gt") for b in ("mmstar", "mathverse") for v in ("full", "img0", "blank")}
    assert set(c["conditions"]) == set(c["run_conditions"]) == want
    for name, spec in c["conditions"].items():
        m, b, v = name.split("-")
        assert spec["dataset"] == b and spec.get("model", "thinking") == {"qi": "instruct", "qt": "thinking", "gt": "glm_thinking"}[m]
        assert spec["kind"] == {"full": "full", "img0": "region_mask", "blank": "blank_image"}[v]
        assert v != "img0" or (spec["region"], spec["from_step"]) == ("image", 0)
    assert c["models"]["instruct"]["max_new_tokens"] == c["model"]["max_new_tokens"] == 8192


@pytest.mark.integration
def test_dry_run_reaches_a_verdict(tmp_path):
    """Every condition on the tiny models, through ./ck, must end in a verdict other than incomplete."""
    import os
    import subprocess
    import sys
    pytest.importorskip("datasets")
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", "E028", "--root", str(tmp_path / "dry")], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=1500, env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads(next((tmp_path / "dry" / "runs").glob("E028-*/analysis/summary.json")).read_text())
    assert s["gate/complete"] is True and s["gate/verdict"] != "incomplete"


def test_the_runner_prepares_every_condition(tmp_path, monkeypatch):
    """run.py for all 18 conditions on fake data, up to the model: the right items, model, cap, mask step and scoring."""
    pytest.importorskip("datasets")
    pytest.importorskip("torch")
    import importlib.util
    from types import SimpleNamespace

    from cuekeep.testing import fake_mathverse, fake_mmstar
    fake_mathverse.build(tmp_path / "mv"), fake_mmstar.build(tmp_path / "ms")
    spec = importlib.util.spec_from_file_location("e028_run", CFG.parent / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "run_condition", lambda cfg, run, items, score: (cfg, items, score))
    sets = [f"datasets.mathverse.from_disk={tmp_path / 'mv'}", "datasets.mathverse.dev_size=1", "datasets.mathverse.offset=1",
            "datasets.mathverse.limit=2", f"datasets.mmstar.from_disk={tmp_path / 'ms'}", "datasets.mmstar.n=2"]
    seen = {}
    for name in load_config(CFG, [])["run_conditions"]:
        cfg, items, score = mod.main(load_config(CFG, [*sets, f"condition={name}"]), SimpleNamespace(dir=tmp_path / name))
        m, b, v = name.split("-")
        assert len(items) == 2 and cfg["model"]["max_new_tokens"] == 8192
        assert ("Instruct" in cfg["model"]["id"], "GLM" in cfg["model"]["id"]) == (m == "qi", m == "gt")
        assert all((it.get("mask_from_step") == 0) is (v == "img0") for it in items)
        seen.setdefault(b, set()).add(tuple(it["id"] for it in items))
        gold = items[0]["answer"]
        assert score(items[0], f"The answer is {gold}")["correct"] is (m == "qi")
        assert score(items[0], f"x </think> The answer is {gold}")["correct"]
    assert all(len(ids) == 1 for ids in seen.values())          # the same items in every condition
