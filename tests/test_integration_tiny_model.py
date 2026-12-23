"""End to end checks of the code that touches the model, on a tiny random Qwen3-VL (the real architecture,
tokenizer and image processor, see cuekeep.testing.tiny_qwen3vl). Runs on CPU in about a minute.

It needs transformers and the config and processor files of Qwen3-VL-4B-Thinking (HF cache or Hub, no weights),
and is skipped when those are unavailable. On the server, run these before any expensive job:
    pytest -q -m integration"""
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cuekeep.tracking import REPO_ROOT  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        return build(tmp_path_factory.mktemp("tiny_qwen3vl"))
    except Exception as e:   # no network and no cached processor files
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")


@pytest.fixture(scope="session")
def adapter(tiny_dir):
    from cuekeep.models import get_adapter
    return get_adapter({"family": "qwen3_vl", "id": str(tiny_dir), "dtype": "float32", "device_map": "cpu",
                        "max_new_tokens": 32, "decoding": "greedy"}, "cpu").load()


def _sample():
    from cuekeep.data.synthetic import load_synthetic
    return load_synthetic({"n": 1, "size": (352, 288)})[0]


def test_adapter_spans_generation_and_phase_split(adapter):
    s = _sample()
    inp = adapter.build_inputs(s["image"], s["question"], system="You are a test.")
    (sp,) = adapter.visual_spans(inp)
    assert sp.num_tokens == sp.grid_h * sp.grid_w == 9 * 11                  # 288/32 x 352/32
    g = adapter.generate(inp, seed=1)
    assert g["num_new_tokens"] == g["token_ids"].numel() > 0
    assert g["prefill_seconds"] is not None and 0 < g["prefill_seconds"] <= g["seconds"]


def test_teacher_forcing_reproduces_greedy_decoding(adapter):
    from cuekeep.analysis.capture import pad_like_input_ids
    s = _sample()
    inp = adapter.build_inputs(s["image"], s["question"])
    new = adapter.generate(inp)["token_ids"]
    P, n = inp["input_ids"].shape[1], new.numel()
    kw = pad_like_input_ids(dict(inp), torch.cat([inp["input_ids"], new[None]], 1))
    with torch.inference_mode():
        logits = adapter.model(**kw, use_cache=False).logits[0]
    assert torch.equal(logits[P - 1 + torch.arange(n)].argmax(-1), new)   # same positions, same tokens


def test_capture_reconstructs_the_models_attention_output(adapter):
    from cuekeep.analysis.capture import KVCapture, pad_like_input_ids
    from cuekeep.cache import attend_full
    s = _sample()
    inp = adapter.build_inputs(s["image"], s["question"])
    (sp,) = adapter.visual_spans(inp)
    new = adapter.generate(inp)["token_ids"]
    P, n = inp["input_ids"].shape[1], new.numel()
    kw = pad_like_input_ids(dict(inp), torch.cat([inp["input_ids"], new[None]], 1))
    cap = KVCapture(adapter.model, [0, 3], (sp.start, sp.end), {"spread": P - 1 + torch.arange(n)},
                    chunk=7, store_dtype=torch.float32)
    with torch.inference_mode(), cap:
        adapter.model.model(**kw, use_cache=False)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping            # hook removed on exit
    for layer in (0, 3):
        r, u = cap.results[layer], cap.results[layer]["spread"]
        H, S, d = u["q"].shape
        kvh = r["k"].shape[0]
        assert r["k"].shape == (kvh, sp.num_tokens, d) and S == n
        rec = attend_full(u["q"].reshape(kvh, -1, d), r["k"], r["v"], d ** -0.5,
                          u["other_lse"].reshape(kvh, -1), u["other_out"].reshape(kvh, -1, d))
        ref = u["attn_out"].reshape(kvh, -1, d)
        assert float(((rec - ref).norm(dim=-1) / ref.norm(dim=-1)).max()) < 1e-5


def _run(args, **env):
    r = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True,
                       env={**os.environ, **env}, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_dump_then_gate_analyses_run(tiny_dir, tmp_path):
    out = _run(["scripts/dump_visual_kv.py", "configs/dump/tiny.yaml", f"model.id={tiny_dir}", "--tag", "pytest"])
    run_dir = REPO_ROOT / out.split("[dump] → ")[1].split()[0]
    units = run_dir / "units"
    rows = [json.loads(l) for l in (run_dir / "manifest.jsonl").read_text().splitlines()]
    assert all(r["status"] == "ok" for r in rows) and len(list(units.glob("*.pt"))) == 8
    for exp in ("E003-attention-shift", "E001-pooled-attention-fidelity"):
        out = _run(["scripts/run.py", f"experiments/{exp}/config.gate.yaml", f"dump_path={units}",
                    "device=cpu", "allow_cpu=true", "--tag", "pytest", "--override-gates", "integration test"])
        rdir = REPO_ROOT / out.split(f"[run] {exp} → ")[1].split()[0]
        summary = json.loads((rdir / "summary.json").read_text())
        assert summary["units"] == 8 and isinstance(summary["gate/pass"], bool)
        if exp.startswith("E001"):
            assert summary["gate/capture_max_rel_err"] < 0.01                # bf16 storage, as on the server


def test_e004_paging_simulation_runs_and_hook_matches_model(tiny_dir):
    out = _run(["scripts/run.py", "experiments/E004-teacher-forced-paging-fidelity/config.gate.yaml",
                f"model.id={tiny_dir}", "device=cpu", "allow_cpu=true", "model.device_map=cpu", "model.dtype=bfloat16",
                "model.max_new_tokens=48", 'method.layers_paged="1:"', "datasets=[{name: synthetic, n: 1, size: [352, 288]}]",
                "--tag", "pytest", "--override-gates", "integration test"])
    exp = "E004-teacher-forced-paging-fidelity"
    rdir = REPO_ROOT / out.split(f"[run] {exp} → ")[1].split()[0]
    s = json.loads((rdir / "summary.json").read_text())
    assert s["samples_ok"] == 1
    assert s["gate/equivalence_kl_mean"] < 1e-4 and s["gate/equivalence_top1"] == 1.0   # hook == model
    rows = [json.loads(l) for l in (rdir / "rows.jsonl").read_text().splitlines()]
    assert {r["condition"] for r in rows} == {"all_resident_vs_base", "cuekeep", "oracle", "prune_once",
                                              "random_regions", "standins_only"}


def test_e005_round1_with_in_process_baseline_runs(tiny_dir):
    out = _run(["scripts/run.py", "experiments/E005-paging-overhead-microbench/config.gate.yaml",
                f"model.id={tiny_dir}", "device=cpu", "model.device_map=cpu", "model.dtype=float32",
                "bench.steps=6", "bench.warmup_steps=2", "bench.visual_tokens=[1024,4096]", "bench.refresh_every=[1,4]",
                "bench.paged_layers=3", "baseline_in_process.rounds=2", "baseline_in_process.tokens_per_round=4",
                "baseline_in_process.visual_tokens=144", "--tag", "pytest"])
    exp = "E005-paging-overhead-microbench"
    rdir = REPO_ROOT / out.split(f"[run] {exp} → ")[1].split()[0]
    s = json.loads((rdir / "summary.json").read_text())
    assert s["in_process/decode_samples"] == 2 * 3 and s["gate/judge"] == "in_process"   # decided 2026-11-24
    assert s["gate/valid"] is False                                # timings only count on CUDA
    assert "batched/n4096/g4/k4/total_ms" in s and "per_layer/n4096/g4/k4/total_ms" in s
