"""Gates G11 to G13 on a tiny random Qwen3-VL (the real architecture and processor, see
cuekeep.testing.tiny_qwen3vl).

It checks that the masking hook is exact where it should change nothing, matches an independent reference where
it masks, keeps decoding and teacher forcing consistent, that the runner resumes after a crash, and that `./ck`
runs E011, E012 and the gate analysis end to end. CPU, about two minutes."""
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
    """The hook sends masked rows through the model's kernel, and a float64 reference computes them from scratch. The
    masked forward must be as close to the reference as the unmasked kernel is (its own float32 error)."""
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
    """Attempt 1 crashes after one item and leaves the debris of a hard kill. Attempt 2 finishes the rest. Every file
    ends with exactly one complete record per item, and the resumed items match a clean run."""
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
    # debris of a hard kill: item 2's .gz records were written but not its row, plus a cut gzip member and a cut row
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
    """`./ck dryrun E013`: E010's four conditions on a fake MathVerse saved to disk, then E013's masks of the whole
    image from E010's full run (items, prompts, reference answers, lengths and token ids), the forced close of every
    capped trace, the G14 analysis with the loop check over the token ids of both experiments, `./ck smoke E013` on
    the tiny model, and a report that brings back the full texts and the smoke check only."""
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
    loops = [json.loads(x) for x in (e13 / "analysis" / "loops.jsonl").read_text().splitlines()]
    assert len(loops) == 3 * (7 + 2)                                              # every trace hits the 16-token cap

    # forced close (amendment): every capped trace is closed with the phrase and answered within the budget (8)
    from cuekeep.conditions.runner import FORCE_PHRASE
    for c in ("full", "img-f0", "img-f50", "vo-img-f0", "fastv33"):
        rows = read_jsonl(e13 / c / "results.jsonl")[0]
        assert all(r["hit_cap"] and r["forced"] and r["forced_mode"] == "thinking" and 0 < r["forced_tokens"] <= 8
                   and r["forced_appended_tokens"] > 0 and isinstance(r["forced_correct"], bool) for r in rows)
        with gzip.open(e13 / c / "outputs.jsonl.gz", "rt") as fh:
            outs = [json.loads(line) for line in fh]
        assert all(o["forced_text"].startswith(FORCE_PHRASE) and "</think>" not in o["text"] for o in outs)
        with gzip.open(e13 / c / "tokens.jsonl.gz", "rt") as fh:
            toks = [json.loads(line) for line in fh]
        assert all(len(t["forced_ids"]) == r["forced_appended_tokens"] + r["forced_tokens"] for t, r in zip(toks, rows))
    assert s["forced/verdict"] in ("front_loaded", "spread", "intermediate")
    assert s["forced/full/forced_same"] + s["forced/full/forced_changed"] == 3
    assert all("forced_correct" in x for x in loops if x["run"].startswith("E013"))

    # ./ck smoke E013 on the tiny model: its runs go to runs/E013/_smoke/, never to the condition folders
    e10_full = root / "runs" / "E010-no-image-control" / "full"
    device = [] if torch.cuda.is_available() else \
        ["device=cpu", "allow_cpu=true", "model.device_map=cpu", "model.dtype=float32"]
    sets = [f"model.id={root / 'tiny'}", *device, f"source_runs.vd={e10_full}", "only_finished=false",
            "forced_close.budget=8", "model.max_new_tokens=12", "item_limit=2", "smoke.expect={forced: true}"]
    before = sorted(p.name for p in e13.iterdir())
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "smoke", "E013", *[x for v in sets for x in ("--set", v)]],
                       cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
                       env={**env, "CUEKEEP_RUNS": str(root / "runs")})
    assert r.returncode == 0 and "SMOKE OK: E013" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    smoke = e13 / "_smoke"
    for c in ("img-f0", "fastv33"):
        rows = read_jsonl(smoke / "runs" / e13.name / c / "results.jsonl")[0]
        assert len(rows) == 2 and all(x["output_tokens"] == 12 and x["forced"] for x in rows)
    assert sorted(p.name for p in e13.iterdir()) == sorted(set(before) | {"_smoke"})
    assert "| img-f0 |" in (smoke / "SMOKE.md").read_text()

    out = tmp_path / "report.txt"
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "report", "E013", "--out", str(out)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=300, env={**env, "CUEKEEP_RUNS": str(root / "runs")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    payload = "".join(line for line in out.read_text().splitlines() if not line.startswith("#"))
    names = tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(payload)))).getnames()
    base = "runs/E013-mathverse-image-cutoff-timing"
    assert f"{base}/img-f0/outputs.jsonl.gz" in names and f"{base}/analysis/loops.jsonl" in names
    assert f"{base}/_smoke/SMOKE.md" in names and f"{base}/_smoke/runs/{base[5:]}/fastv33/outputs.jsonl.gz" in names
    assert not any(n.endswith(("tokens.jsonl.gz", "steps.jsonl.gz")) for n in names)
    assert "Smoke check" in out.read_text()


def test_e014_dry_run_end_to_end(tiny_dir, tmp_path):
    """`./ck dryrun E014`: E010 and E013 on the tiny model, then E014's summary of E013's step logs and the G15
    analysis. Before t a masked trace is the unmasked rerun (same code, same inputs), so its window before t and its
    profile bins before t must equal the unmasked ones, and only steps from t on can differ: this checks that step t
    in the logs is the first masked step. The report brings back the unit rows and trace summaries, not the logs."""
    pytest.importorskip("datasets")
    import base64
    import io
    import lzma
    import tarfile

    from cuekeep.tracking.records import read_jsonl
    root = tmp_path / "dry"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", "E014", "--root", str(root)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0 and "DRY RUN OK: E014" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    e14 = root / "runs" / "E014-dstp-detector-under-image-removal"
    units = read_jsonl(e14 / "summary" / "results.jsonl")[0]
    assert len(units) == 9 and all(u["eligible"] for u in units)              # 3 problems x 3 fractions
    assert sorted({u["t"] for u in units}) == [4, 8, 12]                       # floor(f x 16)
    # bf16 on CUDA (the server's `./ck check`), float32 on the CPU: same-input runs agree to that precision
    same = (lambda a, b: a == pytest.approx(b, abs=1e-2)) if torch.cuda.is_available() else (lambda a, b: a == b)
    for u in units:
        assert u["steps_len_mask"] == u["T_mask"] == 16 and u["steps_len_null"] == u["T_null"] == 16
        assert set(u["signals"]) == {"rvis_cos/1", "key_mass/1", "entropy"}  # the tiny model has 4 layers
        k = u["profile_span"] // u["profile_bin"]                              # bins before t
        for d in u["signals"].values():
            assert same(d["mask"]["before"], d["null"]["before"])
            assert all(a is None and b is None or same(a, b) for a, b in zip(d["mask"]["profile"][:k],
                                                                              d["null"]["profile"][:k]))
    assert any(u["signals"]["rvis_cos/1"]["mask"]["after"] != u["signals"]["rvis_cos/1"]["null"]["after"]
               for u in units)                                                  # the mask does change the step
    traces = read_jsonl(e14 / "summary" / "traces.jsonl")[0]
    assert len(traces) == 7 * 3 and all(t["steps_len"] == t["T"] for t in traces)
    rc = json.loads((e14 / "summary" / "run_config.json").read_text())
    assert len(rc["files"]) == 7 and all(len(f["steps.jsonl.gz"]) == 64 for f in rc["files"].values())
    s = json.loads((e14 / "analysis" / "summary.json").read_text())
    assert s["gate/verdict"] in ("reacts", "weak", "no_reaction", "reacts_opposite") and isinstance(s["gate/pass"], bool)
    assert s["gate/flag_steps_length_mismatch"] == 0 and s["gate/n_units"] == 9

    out = tmp_path / "report.txt"
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "report", "E014", "--out", str(out)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=300, env={**env, "CUEKEEP_RUNS": str(root / "runs")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    payload = "".join(line for line in out.read_text().splitlines() if not line.startswith("#"))
    names = tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(payload)))).getnames()
    base = "runs/E014-dstp-detector-under-image-removal"
    assert {f"{base}/summary/results.jsonl", f"{base}/summary/traces.jsonl", f"{base}/analysis/analysis.md"} <= set(names)
    assert not any(n.endswith(".gz") for n in names)


def _gen_n(adapter, inp, n, policy=None):
    from cuekeep.conditions import VisualKeyMasking
    with torch.inference_mode(), VisualKeyMasking(adapter.model, policy):
        out = adapter.model.generate(**inp, max_new_tokens=n, min_new_tokens=n, do_sample=False, temperature=None,
                                     top_p=None, top_k=None)
    return out[0, inp["input_ids"].shape[1]:].tolist()


@pytest.mark.parametrize("kind", ["full", "fastv", "image_from_3"])
def test_forced_close_continues_under_the_same_condition(adapter, prompt, kind, monkeypatch):
    """Answer mode (thinking already closed): the forced continuation re-prefills prompt + trace under a fresh
    copy of the condition's policy, so it must give exactly the tokens an uninterrupted run would have given,
    and the policy must hide keys during the continuation."""
    from cuekeep.conditions import FastV, RegionMask
    from cuekeep.conditions.runner import build_policy, force_close
    hid = []
    for cls in (FastV, RegionMask):
        def spy(self, *a, _orig=cls.hidden, **k):
            r = _orig(self, *a, **k)
            hid.append(r is not None)
            return r
        monkeypatch.setattr(cls, "hidden", spy)
    inp, sp, P = prompt
    spec = {"full": {"name": "full", "kind": "full"},
            "fastv": {"name": "fastv33", "kind": "fastv", "keep_ratio": 0.3, "k_layer": 2},
            "image_from_3": {"name": "img", "kind": "region_mask", "region": "image", "from_frac": 0.0}}[kind]
    item = {"id": "x", "mask_from_step": 3}
    pol, _ = build_policy(spec, item, sp, P, None)
    whole = _gen_n(adapter, inp, 16, pol)
    pol, _ = build_policy(spec, item, sp, P, None)
    first = _gen_n(adapter, inp, 8, pol)
    assert first == whole[:8]
    hid.clear()
    r = force_close(adapter, spec, item, sp, P, None, inp, first, close_id=first[0], fc={"budget": 8})
    assert r["mode"] == "answer" and r["appended"] == [] and first + r["new"][:8] == whole
    assert any(hid) is (kind != "full")                # the condition is active during the continuation


def test_forced_close_appends_qwens_phrase_when_still_thinking(adapter, prompt):
    from cuekeep.conditions.runner import FORCE_PHRASE, force_close
    inp, sp, P = prompt
    trace = _gen_n(adapter, inp, 8)
    tok = adapter.processor.tokenizer
    think_close = tok.convert_tokens_to_ids("</think>")
    r = force_close(adapter, {"name": "full", "kind": "full"}, {"id": "x"}, sp, P, None, inp, [t for t in trace
                    if t != think_close], close_id=think_close, fc={"budget": 5})
    assert r["mode"] == "thinking" and r["appended"][-2:] == [think_close, tok.encode("\n\n")[0]]
    assert tok.decode(r["appended"]).startswith(FORCE_PHRASE) and "</think>" in r["full_text"]
    assert len(r["new"]) <= 5 and r["text"].startswith(FORCE_PHRASE)
    with pytest.raises(ValueError):
        force_close(adapter, {"name": "dstp", "kind": "dstp"}, {"id": "x"}, sp, P, None, inp, trace, think_close, {})


def test_dstp_readmitted_set_matches_an_independent_computation(adapter, prompt):
    """On real queries and keys: the set DSTP holds after a trigger equals the prefill set plus the top-k of two
    separately normalized softmaxes (Eq. 6), recomputed here without the policy's helpers."""
    from cuekeep.conditions.masking import DSTP, VisualKeyMasking
    inp, sp, P = prompt
    seen = []

    class Capture:
        def observe(self, layer, module, query, key, pos0):
            if layer == 1 and query.shape[2] == 1:
                scale = float(getattr(module, "scaling", query.shape[-1] ** -0.5))
                seen.append((query[0, :, 0].double(), key[0, :, sp.start:sp.end].double(), scale))

    class Record(DSTP):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.sets, self.due = [], False

        def observe(self, layer, module, query, key, pos0):
            before = len(self.triggers)
            super().observe(layer, module, query, key, pos0)
            if layer == self.signal_layer and self.due:         # the step after a trigger is the first to see the set
                self.sets.append(self.active().clone())
                self.due = False
            if len(self.triggers) > before:
                self.due = True

    pol = Record((sp.start, sp.end), P, 0.25, tau=1.01, window=3)
    _gen(adapter, inp, VisualKeyMasking(adapter.model, pol, observers=[Capture()]))
    assert len(pol.triggers) >= 3 and len(pol.sets) >= 3 and len(pol.triggers) - len(pol.sets) in (0, 1)
    for step, got in zip(pol.triggers, pol.sets):
        q, k, scale = seen[step - 1]                        # decode calls are steps 1, 2, ...
        rep = q.shape[0] // k.shape[0]
        score = torch.zeros(k.shape[1], dtype=torch.float64)
        for part in (pol.keep, ~pol.keep):
            idx = torch.nonzero(part).flatten()
            score[idx] = torch.stack([torch.softmax(scale * (k[h // rep][idx] @ q[h]), -1)
                                      for h in range(q.shape[0])]).mean(0)
        want = pol.keep.clone()
        want[torch.topk(score, pol.keep_n).indices] = True
        assert torch.equal(got, want), step


def test_fastv_from_step_shows_the_whole_image_first(adapter, prompt):
    """The schedule of E024 to E026 through the runner's own spec. Until step N decoding is the full model's, bit for
    bit. From N on the visible share is FastV's. N = 0 prunes the trace but not the prompt, so its first token may
    differ."""
    from cuekeep.conditions import VisualKeyMasking
    from cuekeep.conditions.runner import build_policy
    inp, sp, P = prompt
    base_t, base_l = _gen(adapter, inp)
    spec = {"kind": "fastv", "keep_ratio": 0.25, "k_layer": 2}
    for n in (0, 5):
        pol, info = build_policy({**spec, "from_step": n}, {"id": "x"}, sp, P, None)
        _, l = _gen(adapter, inp, VisualKeyMasking(adapter.model, pol))
        assert info == {"pruned_from_step": n}
        assert torch.equal(l[:n], base_l[:n]) and not torch.equal(l[n], base_l[n])
        share = pol.keep_n / pol.n_vis
        assert pol.visible[:n] == [1.0] * n and pol.visible[n:] == pytest.approx([share] * (len(pol.visible) - n))
    static, info = build_policy(spec, {"id": "x"}, sp, P, None)
    _gen(adapter, inp, VisualKeyMasking(adapter.model, static))
    assert info == {} and torch.equal(static.keep, pol.keep)                    # the same kept set, ranked at prefill


def test_budget_matched_fastv_and_the_resume_check(adapter, tmp_path):
    """E025's matched conditions take their keep ratio from the schedule's share over the first `cap` steps.
    A resumed folder refuses a different token cap, because its rows could not be compared."""
    from cuekeep.conditions.runner import resolve_condition, run_condition
    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.tracking import Run, RunConfigChanged
    from cuekeep.tracking.records import read_jsonl

    items = load_synthetic({"n": 2, "size": (352, 288)})
    conditions = {"sched": {"kind": "fastv", "keep_ratio": 0.25, "from_step": 4},
                  "matched": {"kind": "fastv", "keep_ratio_from_run": "sched", "share_at_cap": 1024}}
    cfg = {"condition": "sched", "conditions": conditions, "seed": 0}
    score = lambda it, text: {"pred": None, "correct": False}
    with Run("E999-pytest", cfg, name="sched", root=tmp_path) as run:
        run.finish(run_condition(cfg, run, items, score, adapter=adapter))

    rows = read_jsonl(run.dir / "results.jsonl")[0]
    for r in rows:
        keep = r["kept_tokens"] / r["visual_tokens"]
        want = (4 + keep * (r["output_tokens"] - 4)) / r["output_tokens"]         # 4 whole steps, then FastV
        assert r["visible_by_cap"]["1024"] == pytest.approx(want, abs=1e-4)
    spec = resolve_condition({**cfg, "condition": "matched"}, run.dir.parent / "matched")
    assert spec["keep_ratio"] == pytest.approx(sum(r["visible_by_cap"]["1024"] for r in rows) / 2, abs=1e-4)

    adapter.cfg["max_new_tokens"] = 12
    try:
        with pytest.raises(RunConfigChanged, match="max_new_tokens"):
            with Run("E999-pytest", cfg, name="sched", root=tmp_path) as again:
                run_condition(cfg, again, items, score, adapter=adapter)
    finally:
        adapter.cfg["max_new_tokens"] = 16
