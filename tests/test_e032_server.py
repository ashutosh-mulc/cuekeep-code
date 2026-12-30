"""E032 on the server (cuekeep.analysis.replay_arms): every arm, run through the project's own masking hook, gives the same
hidden states as the stand-alone Kaggle engine of experiments/E032-prompt-or-opening-replay/replay.py. That engine was
checked against the project's policies in tests/test_e032_replay.py, so this ties the server's arms to the same numbers.
Tiny random models on CPU, float32."""
import importlib.util
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cuekeep.analysis.replay_arms import ARMS, SPLIT_ARMS, ArmPolicy, make_policy, replay_trace, row_classes  # noqa: E402
from cuekeep.analysis.teacher_forced import final_hidden, tf_kwargs  # noqa: E402
from cuekeep.conditions.masking import FastV  # noqa: E402
from cuekeep.tracking import REPO_ROOT  # noqa: E402

KAGGLE = REPO_ROOT / "experiments" / "E032-prompt-or-opening-replay" / "replay.py"
spec = importlib.util.spec_from_file_location("e032_kaggle_engine", KAGGLE)
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
E, T, RATIO = 6, 20, 0.333


def test_row_classes_match_the_kaggle_copy():
    for arm in K.ARMS:
        for P, n, e in ((5, 14, 3), (7, 30, 4)):
            assert torch.equal(row_classes(arm, P, n, e), K.row_classes(arm, P, n, e)), (arm, P, n, e)


@pytest.fixture(scope="module", params=["qwen3_vl", "glm4v"])
def setup(request, tmp_path_factory):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F

    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.models import get_adapter
    from cuekeep.testing import tiny_glm4v, tiny_qwen3vl
    build = {"qwen3_vl": tiny_qwen3vl.build, "glm4v": tiny_glm4v.build}[request.param]
    try:
        d = build(tmp_path_factory.mktemp(f"tiny_{request.param}_e032_server"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    ad = get_adapter({"family": request.param, "id": str(d), "dtype": "float32", "device_map": "cpu",
                      "max_new_tokens": T, "decoding": "greedy"}, "cpu").load()
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    inp = ad.build_inputs(s["image"], s["question"])
    (sp,) = ad.visual_spans(inp)
    ids = torch.randint(100, 5000, (T,), generator=torch.Generator().manual_seed(5)).tolist()
    before = dict(F._local_mapping)
    yield ad, inp, sp, ids
    F._local_mapping.clear()                 # leave no entry behind, later tests check that
    F._local_mapping.update(before)


@pytest.mark.integration
@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_matches_the_kaggle_engine(setup, arm):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F
    ad, inp, sp, ids = setup
    P, vis, seed = int(inp["input_ids"].shape[1]), (sp.start, sp.end), 4
    kw, theirs = tf_kwargs(inp, ids), tf_kwargs(inp, ids)
    base = F["sdpa"]
    rep = K.Replay(ad.model, 2, RATIO, chunk=7)
    try:
        rep.set(arm, *vis, P, P + T - 1, E, seed=seed)
        want = rep.hidden(kw, P, T)
    finally:
        F["sdpa"] = base
    pol = make_policy(arm, vis, P, P + T - 1, E, RATIO, 2, seed)
    got = final_hidden(ad.model, theirs, P, T, pol)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-4 * float(want.abs().max())), arm
    if isinstance(pol, ArmPolicy) and arm.startswith("rand"):
        assert int(pol.keep.sum()) == pol.keep_n                     # the random third has FastV's size


@pytest.mark.integration
def test_the_logged_share_is_the_third_on_third_rows(setup):
    ad, inp, sp, ids = setup
    P, vis = int(inp["input_ids"].shape[1]), (sp.start, sp.end)
    pol = ArmPolicy(vis, P, "pp", P + T - 1, E, RATIO, 2, 0)
    final_hidden(ad.model, tf_kwargs(inp, ids), P, T, pol)
    assert abs(pol.visible_fraction(0) - pol.keep_n / pol.n_vis) < 1e-9
    none = make_policy("none", vis, P, P + T - 1, E, RATIO, 2, 0)
    final_hidden(ad.model, tf_kwargs(inp, ids), P, T, none)
    assert none.visible_fraction(E + 1) == 0.0 and none.visible_fraction(E - 1) == 1.0


# ----------------------------------------------------------------------------- amendment 1: the split arms

class ByRule(FastV):
    """The project's hook driven by a plain rule: rule(row, its token is a kept image token) says if the row sees only the
    kept third. Written without the class table, to check it."""

    def __init__(self, vis, P, rule):
        super().__init__(vis, P, RATIO)
        self.rule = rule

    def hidden(self, layer, pos0, n, L, device):
        if layer < self.k_layer:
            return None
        act = self.active()
        hid = torch.zeros(n, self.n_vis, dtype=torch.bool)
        for q in range(n):
            if self.rule(q, self.vs <= q < self.ve and bool(act[q - self.vs])):
                hid[q] = ~act
        return 0, hid, self.vs


def _run(setup, pol):
    ad, inp, _, ids = setup
    return final_hidden(ad.model, tf_kwargs(inp, ids), int(inp["input_ids"].shape[1]), T, pol)


@pytest.mark.integration
@pytest.mark.parametrize("arm", SPLIT_ARMS)
def test_split_arms_follow_the_plain_rule(setup, arm):
    _, inp, sp, _ = setup
    P, vis = int(inp["input_ids"].shape[1]), (sp.start, sp.end)
    rule = {"pc": lambda q, kept: kept or sp.end <= q < P - 1 or q >= P - 1 + E,
            "pk": lambda q, kept: kept or q >= P - 1 + E,
            "pq": lambda q, kept: sp.end <= q < P - 1 or q >= P - 1 + E}[arm]
    assert sp.end < P - 1                                             # the question has rows of its own
    got, want = _run(setup, make_policy(arm, vis, P, P + T - 1, E, RATIO, 2, 0)), _run(setup, ByRule(vis, P, rule))
    tol = 1e-4 * float(want.abs().max())
    assert torch.allclose(got, want, rtol=1e-4, atol=tol)
    for other in [a for a in ("ww", "po", "pc", "pk", "pq") if a != arm]:       # each arm is a different intervention
        assert float((got - _run(setup, make_policy(other, vis, P, P + T - 1, E, RATIO, 2, 0))).abs().max()) > 5 * tol, other


@pytest.mark.integration
def test_damaged_tokens_matter_only_when_something_reads_them(setup):
    """In FastV nothing reads the dropped tokens again, so computing them with the whole image changes no decode step.
    That is why pp needs no fair version and po does."""
    _, inp, sp, _ = setup
    P, vis = int(inp["input_ids"].shape[1]), (sp.start, sp.end)
    fair = _run(setup, ByRule(vis, P, lambda q, kept: kept or q >= sp.end))
    pp = _run(setup, make_policy("pp", vis, P, P + T - 1, E, RATIO, 2, 0))
    assert torch.allclose(fair, pp, rtol=1e-4, atol=1e-4 * float(pp.abs().max()))


@pytest.mark.integration
def test_a_row_has_every_arm(setup):
    ad, inp, _, ids = setup
    row = replay_trace(ad, inp, ids, None, E, RATIO, 2, 4, seed=0)
    assert set(row["arms"]) == set(ARMS + SPLIT_ARMS) and row["think_end"] == T and not row["closed"]
    assert row["arms"]["null"]["from_E"] < 1e-3 * row["arms"]["pp"]["from_E"]
    json.dumps(row)


# ----------------------------------------------------------------------------- run.py and the readings

def _load(name):
    sp = importlib.util.spec_from_file_location(f"e032_{name}", KAGGLE.with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _start(monkeypatch, tmp_path, bad, n=5):
    """run.py's loop with a fake model. The problems in `bad` raise. Returns the problems tried."""
    run, tried = _load("run"), []

    class Adapter:
        model_id = "fake"

        def load(self):
            return self

        def build_inputs(self, image, question, system):
            tried.append(image)
            if image in bad:
                raise RuntimeError("out of memory")
            return {}

        def generate(self, inputs):
            return {"token_ids": torch.tensor([1, 2]), "truncated": False}
    monkeypatch.setattr(run, "get_adapter", lambda cfg, dev: Adapter())
    monkeypatch.setattr(run, "think_close_id", lambda a: 2)
    monkeypatch.setattr(run, "model_revision", lambda a: None)
    monkeypatch.setattr(run, "load_mathverse", lambda c: [{"id": f"p{i}", "image": i, "question": "q"} for i in range(n)])
    monkeypatch.setattr(run, "replay_trace", lambda *a, **k: {"T": 2, "agree": 1.0})
    cfg = {"condition": "c", "conditions": {"c": {"kind": "replay", "model": "qwen", "dataset": "d", "limit": n}}, "model": {
        "max_new_tokens": 4}, "datasets": {"d": {}}, "device": "cpu", "opening": 6, "keep_ratio": RATIO, "k_layer": 2, "profile_bin": 4}
    return lambda: run.main(cfg, SimpleNamespace(dir=tmp_path)), tried


def test_a_failed_problem_leaves_the_condition_unfinished_and_is_tried_again(monkeypatch, tmp_path):
    """./ck never reruns a finished condition, so a run with failures must end as failed."""
    bad = {1, 3}
    go, tried = _start(monkeypatch, tmp_path, bad)
    with pytest.raises(RuntimeError, match="2 of 5 problems failed"):
        go()
    assert tried == [0, 1, 2, 3, 4]
    bad.discard(1)
    tried.clear()
    with pytest.raises(RuntimeError, match="1 of 5"):
        go()
    bad.clear()
    assert go() == {"condition": "c", "n": 5} and tried == [1, 3, 3]


def test_the_rows_pass_the_smoke_check(monkeypatch, tmp_path):
    """./ck smoke finds a condition's rows by their condition field. Without it a good smoke run is reported as failed."""
    from cuekeep.cli import smoke_problems
    from cuekeep.tracking.records import read_jsonl

    go, _ = _start(monkeypatch, tmp_path, {3})
    with pytest.raises(RuntimeError, match="1 of 5"):
        go()
    rows = read_jsonl(tmp_path / "results.jsonl")[0]
    assert len(rows) == 4 and smoke_problems(rows, {}, ["c"]) == []
    assert [r["condition"] for r in read_jsonl(tmp_path / "failed.jsonl")[0]] == ["c"]


def test_a_general_fault_stops_at_once(monkeypatch, tmp_path):
    go, tried = _start(monkeypatch, tmp_path, set(range(5)))
    with pytest.raises(RuntimeError, match="first 3 problems all failed"):
        go()
    assert tried == [0, 1, 2]


BASE = {"null": .01, "pp": 1., "wp": .75, "po": .9, "ww": .4, "late": .6, "rand0": .4, "rand1": .4, "none": 2., "pc": .6, "pk": .55,
        "pq": .42}


def _write(tmp, folder, n=60, **k):
    (tmp / folder).mkdir(exist_ok=True)
    v = {**BASE, **k}
    (tmp / folder / "results.jsonl").write_text("".join(json.dumps(
        {"id": str(i), "order": i, "think_end": 2000, "agree": .999,
         "arms": {a: {"from_E": x * (1 + i % 5), "from_2E": x * (1 + i % 5)} for a, x in v.items()}}) + "\n" for i in range(n)))


def test_amended_readings_by_hand(tmp_path):
    A = _load("analyze")
    _write(tmp_path, "replay-qwen")
    _write(tmp_path, "replay-glm", n=40, pk=.42, pq=.55)
    _write(tmp_path, "replay-glm.old-20261230", n=40, pp=9.)          # a backup must not be read
    (tmp_path / "replay-glm" / "failed.jsonl").write_text('{"order": 3}\n{"order": 77}\n')
    A.main(tmp_path)
    s = json.loads((tmp_path / "summary.json").read_text())
    q, g = s["Qwen"]["amendment_1"], s["GLM"]["amendment_1"]
    assert s["Qwen"]["verdicts"]["R1"] == "prompt" and s["GLM"]["failed"] == 1
    assert q["R1c"] == pytest.approx(.15) and q["verdicts"] == {"R1c": "opening", "R5": "image_tokens"}
    assert q["damaged_tokens"] == pytest.approx(.3) and q["prompt_part"] == pytest.approx(.2)
    assert g["R5"] == pytest.approx(-.13) and g["verdicts"]["R5"] == "question_words"
    assert s["general"]["R1c"] == "opening" and s["general"]["R5"] is None


def test_no_split_reading_without_a_prompt_part_or_with_failed_checks(tmp_path):
    A = _load("analyze")
    _write(tmp_path, "replay-qwen", pc=.4, pk=.4, pq=.4)
    _write(tmp_path, "replay-glm", n=10)
    A.main(tmp_path)
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["Qwen"]["amendment_1"]["verdicts"]["R5"] == "no_prompt_part"
    assert set(s["GLM"]["amendment_1"]["verdicts"].values()) == {"not_used"}
