"""Gates G11–G13 on a tiny random Qwen3-VL (real architecture and processor; see cuekeep.testing.tiny_qwen3vl).

Checks that the masking hook is exact where it should change nothing, matches an independent reference where
it masks, keeps decode and teacher forcing consistent, and that the runner resumes after a crash, and
that `./ck` runs E011, E012 and the gate analysis end to end. CPU, about two minutes.
"""
import json
import os
import subprocess
import sys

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


def test_runner_resumes_after_a_crash_and_repairs_half_written_records(adapter, tmp_path):
    """Attempt 1 crashes after one item and leaves the debris of a hard kill; attempt 2 finishes the rest.
    Every file ends with exactly one complete record per item, and the resumed items match a clean run."""
    import gzip
    from cuekeep.conditions.runner import run_condition
    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.tracking import Run
    from cuekeep.tracking.records import read_jsonl, read_jsonl_gz
    items = load_synthetic({"n": 3, "size": (352, 288)})
    cfg = {"condition": "dstp", "conditions": {"dstp": {"kind": "dstp", "keep_ratio": 0.333}}, "seed": 0}
    calls = []

    def crash_on_second(it, text):
        calls.append(it["id"])
        if len(calls) == 2:
            raise RuntimeError("simulated crash")
        return {"pred": text[-3:], "correct": False}

    with pytest.raises(RuntimeError, match="simulated crash"):
        with Run("E999-pytest", cfg, name="dstp", root=tmp_path) as run:
            run_condition(cfg, run, items, crash_on_second, adapter=adapter)
    d = run.dir
    assert [r["id"] for r in read_jsonl(d / "results.jsonl")[0]] == [items[0]["id"]]
    # debris of a hard kill: item 2's .gz records were written but not its row; a cut gzip member; a cut row
    with gzip.open(d / "tokens.jsonl.gz", "at") as fh:
        fh.write(json.dumps({"id": items[1]["id"], "tokens": [1, 2, 3]}) + "\n")
    with open(d / "outputs.jsonl.gz", "ab") as fh:
        fh.write(gzip.compress(json.dumps({"id": items[1]["id"], "text": "x" * 500}).encode())[:-20])
    with open(d / "results.jsonl", "a") as fh:
        fh.write('{"id": "' + items[1]["id"] + '", "correct": tr')

    with Run("E999-pytest", cfg, name="dstp", root=tmp_path) as run:
        s = run_condition(cfg, run, items, lambda it, text: {"pred": text[-3:], "correct": False}, adapter=adapter)
        run.finish(s)
    res = read_jsonl(d / "results.jsonl")
    assert res[1] and [r["id"] for r in res[0]] == [it["id"] for it in items]
    assert [r["attempt"] for r in res[0]] == [1, 2, 2] and s["n"] == 3 and s["attempts"] == [1, 2]
    for f in ("outputs.jsonl.gz", "tokens.jsonl.gz", "steps.jsonl.gz"):
        recs, clean = read_jsonl_gz(d / f)
        assert clean and [r["id"] for r in recs] == [it["id"] for it in items], f

    with Run("E999-pytest", cfg, name="clean", root=tmp_path) as ref:
        run_condition(cfg, ref, items, lambda it, text: {"pred": text[-3:], "correct": False}, adapter=adapter)
        ref.finish({})
    keys = ("output_tokens", "visible_visual_frac", "prediction", "dstp_triggers")
    assert [{k: r.get(k) for k in keys} for r in res[0]] == \
        [{k: r.get(k) for k in keys} for r in read_jsonl(ref.dir / "results.jsonl")[0]]
    assert read_jsonl_gz(d / "tokens.jsonl.gz")[0] == read_jsonl_gz(ref.dir / "tokens.jsonl.gz")[0]


def test_e011_e012_dry_run_end_to_end(tiny_dir, tmp_path):
    """`./ck dryrun E012`: E011's four conditions (fastv-matched after dstp), its analysis, then E012's nine
    conditions from E011's full run, its analysis, and a second `ck run` of each that finds everything done."""
    pytest.importorskip("matplotlib")
    from cuekeep.tracking.records import read_jsonl
    root = tmp_path / "dry"
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", "E012", "--root", str(root)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=900,
                       env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    assert r.returncode == 0 and "DRY RUN OK: E012" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    e11 = root / "runs" / "E011-counterfactual-chart-pairs"
    rows = {c: read_jsonl(e11 / c / "results.jsonl")[0] for c in ("full", "fastv33", "dstp", "fastv-matched")}
    assert all(len(v) == 6 for v in rows.values())
    mean_dstp = sum(r["visible_visual_frac"] for r in rows["dstp"]) / 6
    assert rows["fastv-matched"][0]["keep_ratio"] == pytest.approx(mean_dstp, abs=1e-4)
    s = json.loads((e11 / "analysis" / "summary.json").read_text())
    assert s["gate/verdict"] in ("hidden_failure", "uniform_damage", "no_gap") and isinstance(s["gate/pass"], bool)
    assert set(json.loads((e11 / "analysis" / "runs_used.json").read_text())) == set(rows)

    e12 = root / "runs" / "E012-evidence-mask-timing"
    full = read_jsonl(e12 / "full" / "results.jsonl")[0]
    assert len(full) == 2 and all(r["id"].endswith("-edit") and r["prefix_match"] for r in full)
    k50 = read_jsonl(e12 / "key-f50" / "results.jsonl")[0]
    assert all(r["mask_from_step"] == r["ref_output_tokens"] // 2 and r["prefix_match"] for r in k50)
    s = json.loads((e12 / "analysis" / "summary.json").read_text())
    assert s["gate/verdict"] in ("mapping_or_task_wrong", "front_loaded", "spread", "intermediate")
    assert s["gate/full_rerun_identical_trace_rate"] == 1.0


def test_e013_dry_run_end_to_end(tiny_dir, tmp_path):
    """`./ck dryrun E013`: E010's four conditions on a fake MathVerse saved to disk, then E013's whole-image masks
    from E010's full run (items, prompts, reference answers, lengths and token ids), the G14 analysis with the
    loop check over both experiments' token ids, and a report that brings back the full texts only."""
    pytest.importorskip("datasets")
    import base64
    import gzip
    import io
    import lzma
    import tarfile

    from cuekeep.tracking.records import read_jsonl
    root = tmp_path / "dry"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", "E013", "--root", str(root)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0 and "DRY RUN OK: E013" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    e10 = read_jsonl(root / "runs" / "E010-no-image-control" / "full" / "results.jsonl")[0]
    e13 = root / "runs" / "E013-mathverse-image-cutoff-timing"
    full = read_jsonl(e13 / "full" / "results.jsonl")[0]
    assert [x["id"] for x in full] == [x["id"] for x in e10]                      # G11's items, in G11's order
    assert all(x["prefix_match"] and x["ref_answer"] == y["extracted_answer"] for x, y in zip(full, e10))
    f50 = read_jsonl(e13 / "img-f50" / "results.jsonl")[0]
    assert all(x["mask_from_step"] == x["ref_output_tokens"] // 2 and x["prefix_match"] for x in f50)
    assert all(x["region"] == "image" and x["region_tokens"] == x["visual_tokens"] and x["visible_visual_frac"] < 1
               for x in f50)
    with gzip.open(e13 / "img-f0" / "steps.jsonl.gz", "rt") as fh:
        steps = [json.loads(line) for line in fh]
    assert len(steps) == 3 and all(s["key_mass"] and set(s["key_mass"]) == set(s["rvis_cos"]) for s in steps)
    assert all(len(v) == len(s["entropy"]) for s in steps for v in s["key_mass"].values())
    s = json.loads((e13 / "analysis" / "summary.json").read_text())
    assert s["gate/verdict"] in ("front_loaded", "spread", "intermediate") and "gate/needs_vo_f0" in s
    assert s["loops/missing_token_ids"] == []
    loops = (e13 / "analysis" / "loops.jsonl").read_text().splitlines()
    assert len(loops) == 3 * (7 + 2)                                              # every trace hits the 16-token cap

    out = tmp_path / "report.txt"
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "report", "E013", "--out", str(out)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=300, env={**env, "CUEKEEP_RUNS": str(root / "runs")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    payload = "".join(line for line in out.read_text().splitlines() if not line.startswith("#"))
    names = tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(payload)))).getnames()
    base = "runs/E013-mathverse-image-cutoff-timing"
    assert f"{base}/img-f0/outputs.jsonl.gz" in names and f"{base}/analysis/loops.jsonl" in names
    assert not any(n.endswith(("tokens.jsonl.gz", "steps.jsonl.gz")) for n in names)
