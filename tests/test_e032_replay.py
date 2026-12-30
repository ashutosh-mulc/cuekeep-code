"""E032's stand-alone replay script against the project's own masking code, on the tiny Qwen3-VL and GLM-4.1V.

The script runs on Kaggle without the project, so it carries its own copy of the masking. Every arm must give the
hidden states that the project's hook gives for the same rows and tokens. CPU, float32."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cuekeep.analysis.teacher_forced import compare, final_hidden, tf_kwargs  # noqa: E402
from cuekeep.conditions.masking import FastV, NullMask, RegionMask  # noqa: E402
from cuekeep.data import split_indices  # noqa: E402
from cuekeep.tracking import REPO_ROOT  # noqa: E402

SCRIPT = next((REPO_ROOT / "experiments").glob("E032-*")) / "replay.py"
spec = importlib.util.spec_from_file_location("e032_replay", SCRIPT)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
E, T, RATIO = 6, 20, 0.333


class Rows(FastV):
    """The project's hook, driven by a plain rule: which decode steps see the whole image, with FastV's set (or a
    given set) everywhere else. Step -1 stands for the prompt."""

    def __init__(self, vis, P, whole, keep=None):
        super().__init__(vis, P, RATIO)
        self.whole, self.given = whole, keep

    def observe(self, layer, module, query, key, pos0):
        super().observe(layer, module, query, key, pos0)
        if self.given is not None and self.keep is not None:
            self._set_active(self.given)

    def hidden(self, layer, pos0, n, L, device):
        if layer < self.k_layer:
            return None
        hid = (~self.active()).repeat(n, 1)
        for row in range(n):
            if self.whole(max(-1, row - (self.P - 1))):
                hid[row] = False
        return 0, hid, self.vs


def test_row_classes_by_hand():
    P, n = 5, 5 + 9                                   # rows 0 to 3 are the prompt, row 4 is decode step 0
    want = {"pp": "11111111111111", "wp": "00001111111111", "po": "11110001111111", "ww": "00000001111111",
            "late": "00001110001111", "rand0": "00000001111111", "none": "00000002222222", "null": "0" * 14}
    for arm, w in want.items():
        assert "".join(str(int(x)) for x in R.row_classes(arm, P, n, 3)) == w, arm


def test_the_problems_are_the_projects_development_split():
    pidx = [str(i) for i in range(1, 789)]
    order = R.dev_problems({"problem_index": pidx + pidx,
                            "problem_version": ["Text Lite"] * 788 + ["Vision Dominant"] * 788}, 100)
    assert [i - 788 for i in order] == split_indices(788, "dev", 150)[:100]


def test_measure_by_hand():
    kl = torch.arange(20, dtype=torch.float64)
    m = R.measure(kl, 18, 4, 8)
    assert m["from_E"] == pytest.approx(sum(range(4, 18)) / 14) and m["from_2E"] == pytest.approx(sum(range(8, 18)) / 10)
    assert m["bins"] == [3.5, 11.5, 16.5]
    assert R.measure(kl, 4, 4, 8)["from_E"] is None


@pytest.fixture(scope="module", params=["qwen3_vl", "glm4v"])
def setup(request, tmp_path_factory):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F

    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.models import get_adapter
    from cuekeep.testing import tiny_glm4v, tiny_qwen3vl
    build = {"qwen3_vl": tiny_qwen3vl.build, "glm4v": tiny_glm4v.build}[request.param]
    try:
        d = build(tmp_path_factory.mktemp(f"tiny_{request.param}_e032"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    ad = get_adapter({"family": request.param, "id": str(d), "dtype": "float32", "device_map": "cpu",
                      "max_new_tokens": T, "decoding": "greedy"}, "cpu").load()
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    inp = ad.build_inputs(s["image"], s["question"])
    (sp,) = ad.visual_spans(inp)
    ids = torch.randint(100, 5000, (T,), generator=torch.Generator().manual_seed(3)).tolist()
    before = dict(F._local_mapping)
    yield ad, inp, sp, ids, str(d)
    F._local_mapping.clear()                 # leave no entry behind, later tests check that
    F._local_mapping.update(before)


def _oracle(arm, vis, P, keep):
    img = range(*vis)
    return {"null": lambda: NullMask(vis, P, 0), "pp": lambda: FastV(vis, P, RATIO),
            "wp": lambda: FastV(vis, P, RATIO, from_step=0), "ww": lambda: FastV(vis, P, RATIO, from_step=E),
            "none": lambda: RegionMask(vis, P, img, E),
            "po": lambda: Rows(vis, P, lambda s: 0 <= s < E),
            "late": lambda: Rows(vis, P, lambda s: s < 0 or E <= s < 2 * E),
            "rand0": lambda: Rows(vis, P, lambda s: s < E, keep), "rand1": lambda: Rows(vis, P, lambda s: s < E, keep)}[arm]()


@pytest.mark.integration
@pytest.mark.parametrize("arm", R.ARMS)
def test_each_arm_matches_the_projects_masking(setup, arm):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F
    ad, inp, sp, ids, _ = setup
    P, vis = int(inp["input_ids"].shape[1]), (sp.start, sp.end)
    base = F["sdpa"]
    kw = R.replay_inputs(inp, ids)
    theirs = tf_kwargs(inp, ids)
    assert set(kw) == set(theirs) and all(torch.equal(kw[k], theirs[k]) for k in kw)
    rep = R.Replay(ad.model, 2, RATIO, chunk=7)
    try:
        ref = rep.hidden(kw, P, T)
        rep.set(arm, *vis, P, P + T - 1, E, seed=4)
        got = rep.hidden(kw, P, T)
        keep, n_keep = rep.keep, rep.n_keep
    finally:
        F["sdpa"] = base
    pol = _oracle(arm, vis, P, keep)
    want_ref, want = final_hidden(ad.model, theirs, P, T), final_hidden(ad.model, theirs, P, T, pol)
    tol = 1e-4 * float(want.abs().max())              # float32 sums taken in other chunks
    assert torch.equal(ref, want_ref)
    assert torch.allclose(got, want, rtol=1e-4, atol=tol)
    if arm in ("pp", "wp", "po", "ww", "late"):
        assert int(keep.sum()) == n_keep == pol.keep_n and torch.equal(keep, FastVKeep(ad, theirs, P, vis))
    if arm != "null":                                 # the arm does something, and far more than the tolerance
        assert float((got - ref).abs().max()) > 20 * tol
    head = ad.model.lm_head
    assert torch.allclose(R.kl_steps(head, ref, got, 9), compare(head, want_ref, want, ids)[0], atol=1e-5)


def FastVKeep(ad, kw, P, vis):
    pol = FastV(vis, P, RATIO)
    final_hidden(ad.model, kw, P, T, pol)
    return pol.keep


@pytest.mark.integration
def test_script_runs_from_the_command_line(setup, tmp_path):
    """The whole script as Kaggle runs it, with the tiny model and three real problems (skipped without the data)."""
    d = setup[-1]
    try:
        from datasets import load_dataset
        load_dataset("AI4Math/MathVerse", "testmini", split="testmini", revision=R.CFG["data_revision"])
    except Exception as e:
        pytest.skip(f"MathVerse is not available: {type(e).__name__}")
    cfg = {"model": d, "revision": None, "dtype": "float32", "device_map": "cpu", "shards": 2, "n_problems": 3,
           "max_new_tokens": 24, "opening": 6, "bin": 4, "out": str(tmp_path), "transformers": None}
    p = subprocess.run([sys.executable, str(SCRIPT)], env={**os.environ, "REPLAY_CFG": json.dumps(cfg)},
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    rows = [json.loads(l) for f in sorted(tmp_path.glob("rows_*.jsonl")) for l in open(f)]
    assert sorted(r["order"] for r in rows) == [0, 1, 2] and all(set(r["arms"]) == set(R.ARMS) for r in rows)
    assert all(r["agree"] > 0.9 for r in rows)        # the replay predicts the trace that the model itself wrote


@pytest.mark.integration
def test_a_failing_problem_is_logged_and_the_rest_go_on(setup, tmp_path, monkeypatch):
    """Problem 1 of 4 fails. The others are stored, and a restart runs only the missing one."""
    datasets = pytest.importorskip("datasets")
    from cuekeep.data.synthetic import load_synthetic
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    rows = [{"problem_index": str(i), "problem_version": "Vision Dominant", "sample_index": str(i), "image": s["image"],
             "query_cot": s["question"]} for i in range(200)]

    class DS(list):
        def __getitem__(self, k):
            return [r[k] for r in rows] if isinstance(k, str) else rows[k]
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: DS(rows))
    cfg = {**R.CFG, "model": setup[-1], "revision": None, "dtype": "float32", "device_map": "cpu", "n_problems": 4,
           "max_new_tokens": 12, "opening": 4, "bin": 4, "out": str(tmp_path)}
    real, calls, base = R.replay_trace, [], F["sdpa"]

    def flaky(*a):
        calls.append(a[-1])
        if a[-1] == 1 and calls.count(1) == 1:
            raise RuntimeError("the unmasked pass has values that are not finite")
        return real(*a)
    monkeypatch.setattr(R, "replay_trace", flaky)
    try:
        for want, failed in (([0, 2, 3], 1), ([0, 2, 3, 1], 1)):
            R.worker(cfg, 0, 1)
            F["sdpa"] = base
            assert [json.loads(l)["order"] for l in open(next(tmp_path.glob("rows_*.jsonl")))] == want
            assert [json.loads(l)["order"] for l in open(next(tmp_path.glob("failed_*.jsonl")))] == [1] * failed
    finally:
        F["sdpa"] = base
    assert calls == [0, 1, 2, 3, 1]


def test_the_hash_leaves_out_the_line_that_picks_the_run(tmp_path, monkeypatch):
    import hashlib
    f = tmp_path / "script.py"
    f.write_text('import os; os.environ["REPLAY_RUN"] = "glm"\n' + SCRIPT.read_text())
    monkeypatch.setattr(R, "__file__", str(f))
    assert R.script_hash() == hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    assert R.RUNS["glm"]["device_map"] == "auto" and R.RUNS["qwen"] == {} and R.CFG["n_problems"] == 80


# ----------------------------------------------------------------------------- the readings

aspec = importlib.util.spec_from_file_location("e032_analyze", SCRIPT.with_name("analyze.py"))
A = importlib.util.module_from_spec(aspec)
aspec.loader.exec_module(A)


def _rows(n=60, agree=0.995, end=2000, **k):
    """n problems whose KL per arm is a fixed multiple of a problem's own scale."""
    base = {"null": .01, "pp": 1., "wp": .9, "po": .6, "ww": .5, "late": .8, "rand0": .75, "rand1": .75, "none": 2.}
    base.update(k)
    return [{"id": str(i), "order": i, "think_end": end, "agree": agree,
             "arms": {a: {"from_E": v * (1 + i % 5), "from_2E": v * (1 + i % 5)} for a, v in base.items()}} for i in range(n)]


def test_readings_by_hand():
    r = A.readings(_rows(), "Qwen")
    assert r["R1"] == pytest.approx(.3) and r["R2"] == pytest.approx(.3 / .9) and r["R3"] == pytest.approx(1.5)
    assert r["R4"] == pytest.approx(4) and r["schedule_over_fastv"] == pytest.approx(.5) and not r["not_valid"]
    assert r["verdicts"] == {"R1": "opening", "R2": "opening_special", "R3": "choice_matters"}


@pytest.mark.parametrize("change, verdict", [
    ({"wp": .6, "po": .9}, {"R1": "prompt"}), ({"wp": .65, "po": .6}, {"R1": "not_separated"}),
    ({"late": .3}, {"R2": "later_window_better"}), ({"late": .5}, {"R2": "not_separated"}),
    ({"rand0": .5, "rand1": .5}, {"R3": "any_third_does"}), ({"rand0": .4, "rand1": .4}, {"R3": "unclear"})])
def test_other_outcomes(change, verdict):
    v = A.readings(_rows(**change), "GLM")["verdicts"]
    assert {k: v[k] for k in verdict} == verdict


def test_a_noisy_difference_is_not_a_reading():
    rows = _rows()
    for r in rows:                                    # one problem carries the whole effect
        r["arms"]["wp"]["from_E"] = r["arms"]["po"]["from_E"]
    rows[0]["arms"]["wp"]["from_E"] += 40
    r = A.readings(rows, "Qwen")
    assert r["R1"] > .1 and r["verdicts"]["R1"] == "not_separated"


@pytest.mark.parametrize("kw", [{"n": 40}, {"agree": .9}, {"null": .2}, {"ww": .9}, {"end": 300}])
def test_a_failed_check_blocks_every_reading(kw):
    r = A.readings(_rows(**kw), "Qwen")
    assert r["not_valid"] and set(r["verdicts"].values()) == {"not_used"}
    if "ww" in kw:                                    # only Qwen has a reference value from E015
        assert not A.readings(_rows(**kw), "GLM")["not_valid"]


def test_failed_problems_block_the_readings_above_ten_percent(tmp_path):
    assert not A.readings(_rows(), "Qwen", failed=6)["not_valid"]
    assert "problems failed" in A.readings(_rows(), "Qwen", failed=7)["not_valid"][0]
    (tmp_path / "rows_Qwen3-VL-4B-Thinking_float16_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    (tmp_path / "failed_Qwen3-VL-4B-Thinking_float16_0.jsonl").write_text('{"order": 3}\n{"order": 70}\n{"order": 70}\n')
    A.main(tmp_path)                                  # problem 3 got its row in a later try, 70 never did
    assert json.loads((tmp_path / "summary.json").read_text())["Qwen"]["failed"] == 1


def test_r2_needs_its_own_problems(tmp_path):
    r = A.readings(_rows(end=560), "Qwen")
    assert r["n_from_2E"] == 0 and r["verdicts"]["R2"] == "not_used" and r["verdicts"]["R1"] == "opening"


def test_general_needs_both_models(tmp_path):
    w = lambda name, rows: (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    w("rows_Qwen3-VL-4B-Thinking_float16_0.jsonl", _rows()[::2])
    w("rows_Qwen3-VL-4B-Thinking_float16_1.jsonl", _rows()[1::2])
    A.main(tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text())["general"]["R1"] is None
    w("rows_GLM-4.1V-9B-Thinking_float16_0.jsonl", _rows(n=30, wp=.6, po=.9))
    A.main(tmp_path)
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["Qwen"]["n"] == 60 and s["GLM"]["verdicts"]["R1"] == "prompt"
    assert s["general"] == {"R1": None, "R2": "opening_special", "R3": "choice_matters"}
