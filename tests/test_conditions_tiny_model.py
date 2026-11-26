"""Gates G11–G13 on a tiny random Qwen3-VL (real architecture and processor; see cuekeep.testing.tiny_qwen3vl).

Checks that the masking hook is exact where it should change nothing, matches an independent reference where
it masks, keeps decode and teacher forcing consistent, and that the runner, the parallel launcher, E011, E012
and the gate analysis run end to end. CPU, about a minute.
"""
import json
import os
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cuekeep.tracking import REPO_ROOT  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        return build(tmp_path_factory.mktemp("tiny_qwen3vl_cond"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")


@pytest.fixture(scope="module")
def adapter(tiny_dir):
    from cuekeep.models import get_adapter
    return get_adapter({"family": "qwen3_vl", "id": str(tiny_dir), "dtype": "float32", "device_map": "cpu",
                        "max_new_tokens": 16, "decoding": "greedy"}, "cpu").load()


@pytest.fixture(scope="module")
def prompt(adapter):
    from cuekeep.data.synthetic import load_synthetic
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    inp = adapter.build_inputs(s["image"], s["question"])
    (sp,) = adapter.visual_spans(inp)
    return inp, sp, int(inp["input_ids"].shape[1])


def _gen(adapter, inp, hook=None):
    from contextlib import nullcontext
    with torch.inference_mode(), (hook or nullcontext()):
        out = adapter.model.generate(**inp, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     return_dict_in_generate=True, output_logits=True)
    P = inp["input_ids"].shape[1]
    return out.sequences[0, P:], torch.stack(out.logits)[:, 0]


def test_policies_that_hide_nothing_are_bit_exact(adapter, prompt):
    from cuekeep.conditions import FastV, RegionMask, VisualKeyMasking
    inp, sp, P = prompt
    base_t, base_l = _gen(adapter, inp)
    for pol in (None, FastV((sp.start, sp.end), P, 1.0), RegionMask((sp.start, sp.end), P, range(sp.start, sp.end), 10_000)):
        hook = VisualKeyMasking(adapter.model, pol)
        t, l = _gen(adapter, inp, hook)
        assert torch.equal(t, base_t) and torch.equal(l, base_l) and hook.masked_calls == 0
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping                 # hook removed on exit


def test_region_mask_leaves_earlier_steps_bit_exact(adapter, prompt):
    from cuekeep.conditions import RegionMask, VisualKeyMasking
    inp, sp, P = prompt
    base_t, base_l = _gen(adapter, inp)
    for t0 in (0, 3):
        pol = RegionMask((sp.start, sp.end), P, range(sp.start, sp.end), t0)
        t, l = _gen(adapter, inp, VisualKeyMasking(adapter.model, pol))
        assert torch.equal(l[:t0], base_l[:t0])                                 # steps before t untouched
        assert not torch.equal(l[t0], base_l[t0])                               # the first masked step changes
        assert pol.visible[:t0] == [1.0] * t0 and pol.visible[t0] == 0.0


def test_fastv_decode_matches_teacher_forcing(adapter, prompt):
    from cuekeep.analysis.capture import pad_like_input_ids
    from cuekeep.conditions import FastV, VisualKeyMasking
    inp, sp, P = prompt
    pol = FastV((sp.start, sp.end), P, 0.3)
    toks, _ = _gen(adapter, inp, VisualKeyMasking(adapter.model, pol))
    kw = pad_like_input_ids(dict(inp), torch.cat([inp["input_ids"], toks[None]], 1))
    pol2 = FastV((sp.start, sp.end), P, 0.3)
    with torch.inference_mode(), VisualKeyMasking(adapter.model, pol2):
        lg = adapter.model(**kw, use_cache=False).logits[0]
    assert torch.equal(pol2.keep, pol.keep)
    assert torch.equal(lg[P - 1 + torch.arange(toks.numel())].argmax(-1), toks)


def test_masked_rows_match_an_independent_reference(adapter, prompt):
    """The hook routes masked rows through the model's kernel; a float64 reference computes them from scratch.
    The masked forward must be as close to the reference as the unmasked kernel is (its own float32 error)."""
    from cuekeep.analysis.capture import pad_like_input_ids
    from cuekeep.conditions import FastV, RegionMask, VisualKeyMasking
    from cuekeep.testing.reference_attention import ReferenceAttention as _Reference
    inp, sp, P = prompt
    toks, _ = _gen(adapter, inp)
    kw = pad_like_input_ids(dict(inp), torch.cat([inp["input_ids"], toks[None]], 1))

    def logits(ctx):
        with torch.inference_mode(), ctx:
            return adapter.model(**kw, use_cache=False).logits[0, P - 1:].double()

    def rel(a, b):
        return float((a - b).abs().max() / b.abs().max())

    floor = rel(logits(VisualKeyMasking(adapter.model, None)), logits(_Reference(adapter.model, lambda *a: None)))
    assert floor < 1e-5                                                       # float32 kernel vs float64 reference

    pol = FastV((sp.start, sp.end), P, 0.3)
    got = logits(VisualKeyMasking(adapter.model, pol))
    vis_hidden = torch.zeros(kw["input_ids"].shape[1], dtype=torch.bool)
    vis_hidden[sp.start:sp.end] = ~pol.keep

    def fastv_hide(layer, qpos, L):
        return vis_hidden[:L][None].expand(qpos.numel(), -1) if layer >= 2 else None
    assert rel(got, logits(_Reference(adapter.model, fastv_hide))) <= 4 * floor

    t0, region = 3, torch.arange(sp.start, sp.start + 20)
    got = logits(VisualKeyMasking(adapter.model, RegionMask((sp.start, sp.end), P, region.tolist(), t0)))

    def region_hide(layer, qpos, L):
        h = torch.zeros(qpos.numel(), L, dtype=torch.bool)
        h[(qpos >= P - 1 + t0).nonzero().flatten()[:, None], region[None]] = True
        return h
    assert rel(got, logits(_Reference(adapter.model, region_hide))) <= 4 * floor


def test_dstp_trigger_cadence_and_never_trigger_equals_fastv(adapter, prompt):
    from cuekeep.conditions import DSTP, FastV, VisualKeyMasking
    inp, sp, P = prompt
    always = DSTP((sp.start, sp.end), P, 0.25, tau=1.01, window=3)
    _gen(adapter, inp, VisualKeyMasking(adapter.model, always))
    assert always.triggers == [1, 5, 9, 13]                                    # window 3, then one revert step
    assert all(0.25 <= v <= 0.51 for v in always.visible)
    never = DSTP((sp.start, sp.end), P, 0.25, tau=-2.0, window=3)
    fastv = FastV((sp.start, sp.end), P, 0.25)
    t1, l1 = _gen(adapter, inp, VisualKeyMasking(adapter.model, never))
    t2, l2 = _gen(adapter, inp, VisualKeyMasking(adapter.model, fastv))
    assert never.triggers == [] and torch.equal(t1, t2) and torch.equal(l1, l2)


def test_runner_writes_the_shared_schema_for_every_condition(adapter, tmp_path):
    import gzip
    from cuekeep.conditions.runner import run_condition
    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.tracking import Run
    items = load_synthetic({"n": 2, "size": (352, 288)})
    for it in items:
        it["region"] = {"bbox": [40, 30, 140, 120], "img_size": [352, 288]}
        it["mask_from_step"], it["mask_from_frac"] = 0, 0.0
        it["row_extra"] = {"dataset": "synthetic"}
    conditions = {"full": {"kind": "full"}, "fastv": {"kind": "fastv", "keep_ratio": 0.333},
                  "dstp": {"kind": "dstp", "keep_ratio": 0.333}, "blank": {"kind": "blank_image"},
                  "blank-mean": {"kind": "blank_image_mean"}, "key": {"kind": "region_mask", "region": "key", "from_frac": 0.0},
                  "rand": {"kind": "region_mask", "region": "random", "from_frac": 0.0}}
    keys = {"id", "condition", "kind", "keep_ratio", "prediction", "extracted_answer", "correct", "output_tokens",
            "think_closed", "hit_cap", "wall_clock_s", "peak_gpu_mem", "visible_visual_frac", "visual_tokens"}
    rows = {}
    for name in conditions:
        cfg = {"condition": name, "conditions": conditions, "seed": 0, "probe": {"layers": [1, 18]}}
        with Run("E999-pytest", cfg, tag=name, root=tmp_path) as run:
            s = run_condition(cfg, run, items, lambda it, text: {"pred": text[-3:], "correct": False}, adapter=adapter)
            run.finish(s)
        res = [json.loads(l) for l in (run.dir / "results.jsonl").read_text().splitlines()]
        assert len(res) == 2 and keys <= set(res[0]) and s["n"] == 2
        rc = json.loads((run.dir / "run_config.json").read_text())
        assert rc["condition"]["name"] == name and rc["max_new_tokens"] == 16 and rc["probe_layers"] == [1]
        with gzip.open(run.dir / "steps.jsonl.gz", "rt") as fh:
            steps = [json.loads(l) for l in fh]
        assert len(steps[0]["rvis_cos"]["1"]) == res[0]["output_tokens"] == len(steps[0]["entropy"])
        assert steps[0]["rvis_cos"]["1"][0] == pytest.approx(1.0)              # step 0 is the anchor
        rows[name] = res
    assert all(r["visible_visual_frac"] == 1.0 for c in ("full", "blank", "blank-mean") for r in rows[c])
    assert all(abs(r["visible_visual_frac"] - round(0.333 * r["visual_tokens"]) / r["visual_tokens"]) < 1e-4 for r in rows["fastv"])
    assert all(r["visible_visual_frac"] >= rows["fastv"][0]["visible_visual_frac"] - 1e-9 for r in rows["dstp"])
    key, rand = rows["key"][0], rows["rand"][0]
    assert key["region_tokens"] == rand["region_tokens"] == key["key_tokens"] and rand["region_rect"] != key["region_rect"]
    assert key["visible_visual_frac"] == pytest.approx(1 - key["region_tokens"] / key["visual_tokens"], abs=1e-4)
    assert rows["blank"][0]["prompt_tokens"] == rows["full"][0]["prompt_tokens"]          # same layout


def _run(args, **env):
    r = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True,
                       env={**os.environ, **env}, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _latest(exp, tag):
    found = sorted((REPO_ROOT / "runs" / exp).glob(f"*-{tag}"))
    assert found, f"no run for {tag}"
    return found[-1]


def test_e011_e012_and_gate_analysis_end_to_end(tiny_dir, tmp_path):
    pytest.importorskip("matplotlib")
    pairs = tmp_path / "pairs"
    _run(["scripts/make_pairs.py", "--out", str(pairs), "--n", "3", "--seed", "5", "--size", "352", "288"])
    common = [f"model.id={tiny_dir}", "device=cpu", "allow_cpu=true", "model.device_map=cpu", "model.dtype=float32",
              "model.max_new_tokens=10", f"pairs_dir={pairs}"]
    pre = f"pt{os.getpid()}{int(time.time()) % 100000}-"
    e11 = "experiments/E011-counterfactual-chart-pairs/config.gate.yaml"
    sets = [x for c in common + ["n_pairs=3", "pairs_expected_sha256=null"] for x in ("--set", c)]
    out = _run(["scripts/run_conditions.py", e11, "--jobs", "2", "--tag-prefix", pre, *sets])
    assert "failed: none" in out
    exp11 = "E011-counterfactual-chart-pairs"
    dirs = {c: _latest(exp11, pre + c) for c in ("full", "fastv33", "dstp")}
    _run(["scripts/run_conditions.py", e11, "--conditions", "fastv-matched", "--jobs", "1", "--tag-prefix", pre, *sets,
          "--set", f"conditions.fastv-matched.keep_ratio_from_run={dirs['dstp']}"])
    dirs["fastv-matched"] = _latest(exp11, pre + "fastv-matched")
    rows = [json.loads(l) for l in (dirs["fastv-matched"] / "results.jsonl").read_text().splitlines()]
    dstp = [json.loads(l) for l in (dirs["dstp"] / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and rows[0]["keep_ratio"] == pytest.approx(sum(r["visible_visual_frac"] for r in dstp) / 6, abs=1e-4)
    out = _run(["scripts/analyze_gates.py", e11, "--runs", *map(str, dirs.values())])
    s = json.loads((_latest(exp11, "analysis") / "summary.json").read_text())
    assert s["gate/verdict"] in ("hidden_failure", "uniform_damage", "no_gap") and isinstance(s["gate/pass"], bool)
    assert "fastv-matched" in out

    e12 = "experiments/E012-evidence-mask-timing/config.gate.yaml"
    sets12 = [x for c in common + [f"source_run={dirs['full']}", "n_items=2", "require_correct_both=false"]
              for x in ("--set", c)]
    out = _run(["scripts/run_conditions.py", e12, "--conditions", "full", "key-f0", "rand-f0", "key-f50", "--jobs", "2",
                "--tag-prefix", pre, *sets12, "--override-gates", "integration test"])
    assert "failed: none" in out
    exp12 = "E012-evidence-mask-timing"
    d12 = {c: _latest(exp12, pre + c) for c in ("full", "key-f0", "rand-f0", "key-f50")}
    full_rows = [json.loads(l) for l in (d12["full"] / "results.jsonl").read_text().splitlines()]
    assert len(full_rows) == 2 and all(r["id"].endswith("-edit") for r in full_rows)
    assert all(r["prefix_match"] for r in full_rows)                           # deterministic rerun of the G12 trace
    k50 = [json.loads(l) for l in (d12["key-f50"] / "results.jsonl").read_text().splitlines()]
    assert all(r["mask_from_step"] == r["ref_output_tokens"] // 2 and r["prefix_match"] for r in k50)
    _run(["scripts/analyze_gates.py", e12, "--runs", *map(str, d12.values())])
    s = json.loads((_latest(exp12, "analysis") / "summary.json").read_text())
    assert s["gate/verdict"] in ("mapping_or_task_wrong", "front_loaded", "spread", "intermediate")
    assert s["gate/full_rerun_identical_trace_rate"] == 1.0
