"""E015 on a tiny random Qwen3-VL. A teacher forced pass under a policy gives the same next token predictions as
generating under that policy, step for step (row P-1+s is decode step s), for every policy E015 uses. The
replayed DSTP schedule equals the one made while decoding, and `./ck dryrun E015` runs end to end. CPU, float32."""
import gzip
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cuekeep.tracking import REPO_ROOT  # noqa: E402

pytestmark = pytest.mark.integration
N = 24


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    from cuekeep.models import get_adapter
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        d = build(tmp_path_factory.mktemp("tiny_qwen3vl_tf"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    return get_adapter({"family": "qwen3_vl", "id": str(d), "dtype": "float32", "device_map": "cpu",
                        "max_new_tokens": N, "decoding": "greedy"}, "cpu").load()


@pytest.fixture(scope="module")
def prompt(adapter):
    from cuekeep.data.synthetic import load_synthetic
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    inp = adapter.build_inputs(s["image"], s["question"])
    (sp,) = adapter.visual_spans(inp)
    return inp, sp, int(inp["input_ids"].shape[1])


def _decode(adapter, inp, policy=None):
    """Greedy generation of N tokens under `policy`: (token ids, raw logits per step [N, V])."""
    from cuekeep.conditions import VisualKeyMasking
    with torch.inference_mode(), VisualKeyMasking(adapter.model, policy):
        out = adapter.model.generate(**inp, max_new_tokens=N, min_new_tokens=N, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, return_dict_in_generate=True, output_logits=True)
    return out.sequences[0, inp["input_ids"].shape[1]:].tolist(), torch.stack(out.logits)[:, 0]


def _tf_logits(adapter, inp, ids, policy=None):
    from cuekeep.analysis.teacher_forced import final_hidden, tf_kwargs
    P = inp["input_ids"].shape[1]
    h = final_hidden(adapter.model, tf_kwargs(inp, ids), P, len(ids), policy)
    with torch.no_grad():
        return adapter.model.lm_head(h)


def _close(a, b):
    """float32 on the CPU: decode (one row at a time) and teacher forcing (all rows at once) sum in different orders,
    so they agree to round-off, not bit for bit."""
    return torch.allclose(a, b, rtol=1e-4, atol=1e-4 * float(b.abs().max()))


def _policies(sp, P):
    from cuekeep.conditions.masking import FastV, NullMask, RegionMask
    vis, img = (sp.start, sp.end), range(sp.start, sp.end)
    return {
        "unmasked": lambda: None,
        "null": lambda: NullMask(vis, P, 0),
        "image@0/all": lambda: RegionMask(vis, P, img, 0),
        "image@7/all": lambda: RegionMask(vis, P, img, 7),
        "image@3/layers2-3": lambda: RegionMask(vis, P, img, 3, layers=[2, 3]),
        "image@0/layer0": lambda: RegionMask(vis, P, img, 0, layers=[0]),
        "fastv": lambda: FastV(vis, P, 0.3),
        "sched5": lambda: FastV(vis, P, 0.3, from_step=5),
    }


@pytest.mark.parametrize("name", ["unmasked", "null", "image@0/all", "image@7/all", "image@3/layers2-3",
                                  "image@0/layer0", "fastv", "sched5"])
def test_teacher_forced_pass_matches_decoding_under_the_same_policy(adapter, prompt, name):
    inp, sp, P = prompt
    make = _policies(sp, P)[name]
    ids, dec = _decode(adapter, inp, make())
    tf = _tf_logits(adapter, inp, ids, make())
    assert _close(tf, dec), (tf - dec).abs().max()
    assert tf.argmax(-1).tolist() == ids


def test_masks_change_what_they_should_and_nothing_before(adapter, prompt):
    """Rows before the mask step are bit exact (the base kernel runs them), and the masks differ from each other."""
    from cuekeep.analysis.teacher_forced import argmax_agreement, compare, final_hidden, tf_kwargs
    inp, sp, P = prompt
    ids, _ = _decode(adapter, inp)
    kw, head = tf_kwargs(inp, ids), adapter.model.lm_head
    pols = _policies(sp, P)
    ref = final_hidden(adapter.model, kw, P, N)
    assert argmax_agreement(head, ref, ids) == 1.0
    kl = {k: compare(head, ref, final_hidden(adapter.model, kw, P, N, f()), ids)[0] for k, f in pols.items()}
    assert float(kl["unmasked"].abs().max()) == 0.0
    assert float(kl["null"].max()) < 1e-6                                       # round-off only
    assert float(kl["image@7/all"][:7].abs().max()) == 0.0 and float(kl["image@7/all"][7:].max()) > 1e-4
    assert float(kl["image@3/layers2-3"][:3].abs().max()) == 0.0
    assert float(kl["sched5"][:5].abs().max()) == 0.0 and float(kl["sched5"][5:].max()) > 1e-4
    assert not torch.allclose(kl["image@3/layers2-3"], kl["image@7/all"])
    assert float(kl["image@0/all"].sum()) > float(kl["image@0/layer0"].sum()) > 0   # fewer layers, less change
    kl2, dlp = compare(head, ref, final_hidden(adapter.model, kw, P, N, pols["image@0/all"]()), ids)
    lr = torch.log_softmax(head(ref).float(), -1)
    lc = torch.log_softmax(head(final_hidden(adapter.model, kw, P, N, pols["image@0/all"]())).float(), -1)
    want = (lr.exp() * (lr - lc)).sum(-1).double()
    assert torch.allclose(kl2, want, rtol=1e-5, atol=1e-9)
    tgt = torch.tensor(ids)
    assert torch.allclose(dlp, (lc.gather(1, tgt[:, None]) - lr.gather(1, tgt[:, None]))[:, 0].double(), atol=1e-6)


def _dstp_pair(sp, P, tau, window=3):
    from cuekeep.conditions.masking import DSTP, TeacherForcedDSTP
    vis = (sp.start, sp.end)
    return DSTP(vis, P, 0.25, tau=tau, window=window), \
        lambda **kw: TeacherForcedDSTP(vis, P, 0.25, tau=tau, window=window, **kw)


def test_replayed_dstp_equals_decode_time_dstp(adapter, prompt):
    """The schedule is read at layer K-1 before any masking, so replaying it on the decoded trace gives the same
    triggers, readmitted tokens and predictions. Checked with a tau that always fires and with a tau between two
    scores."""
    inp, sp, P = prompt
    always, make_tf = _dstp_pair(sp, P, 1.01)
    ids, dec = _decode(adapter, inp, always)
    tf_pol = make_tf()
    tf = _tf_logits(adapter, inp, ids, tf_pol)
    assert always.triggers == tf_pol.dstp_triggers == tf_pol.triggers == [1, 5, 9, 13, 17, 21]
    assert tf_pol.readmitted == always.readmitted
    assert _close(tf, dec) and tf.argmax(-1).tolist() == ids
    assert tf_pol.visible == pytest.approx(always.visible, abs=1e-9)
    sc = sorted(tf_pol.scores[1:])                                              # every step's score on this trace
    mid = sc[len(sc) // 4: 3 * len(sc) // 4 + 1]
    k = max(range(len(mid) - 1), key=lambda i: mid[i + 1] - mid[i])
    tau = (mid[k] + mid[k + 1]) / 2                                             # mid-range, in the widest gap
    mid, make_tf = _dstp_pair(sp, P, tau)
    ids, dec = _decode(adapter, inp, mid)
    tf_pol = make_tf()
    tf = _tf_logits(adapter, inp, ids, tf_pol)
    assert mid.triggers == tf_pol.dstp_triggers and 0 < len(mid.triggers)
    assert _close(tf, dec) and tf.argmax(-1).tolist() == ids


def test_dstp_variants_split_and_randomise_the_windows(adapter, prompt):
    from cuekeep.analysis.teacher_forced import final_hidden, tf_kwargs
    inp, sp, P = prompt
    always, make_tf = _dstp_pair(sp, P, 1.01)
    ids, _ = _decode(adapter, inp, always)
    kw = tf_kwargs(inp, ids)
    pols = {k: make_tf(**a) for k, a in {"all": {}, "early": {"windows": "early", "split": 10},
                                         "late": {"windows": "late", "split": 10},
                                         "random": {"windows": "random", "seed": 3}}.items()}
    for p in pols.values():
        final_hidden(adapter.model, kw, P, N, p)
    assert pols["early"].triggers == [1, 5, 9] and pols["late"].triggers == [13, 17, 21]
    rand = []                                       # 6 windows in 23 steps leave C(8, 6) = 28 placements
    for seed in range(8):
        p = make_tf(windows="random", seed=seed)
        final_hidden(adapter.model, kw, P, N, p)
        assert len(p.triggers) == 6 and all(b - a >= 4 for a, b in zip(p.triggers, p.triggers[1:]))
        rand.append(tuple(p.triggers))
    assert len(set(rand)) > 1 and any(r != tuple(pols["all"].triggers) for r in rand)
    base = pols["all"].keep_n / pols["all"].n_vis                               # FastV's share, outside windows
    extra = {k: sum(v - base for v in p.visible) for k, p in pols.items()}
    assert extra["all"] > 0 and extra["early"] + extra["late"] == pytest.approx(extra["all"])
    with pytest.raises(ValueError):
        make_tf(windows="early")                                                # needs a split


def test_e015_dry_run_end_to_end(tmp_path):
    """`./ck dryrun E015`: E010 and E013 on the tiny model, then E015's teacher-forced passes over E013's unmasked
    traces and the G16 analysis. A cell that hides the image from step t leaves every step before t exactly as the
    unmasked pass (zero KL in the stored profile, bin 4, on the CPU), and changes steps from t on."""
    pytest.importorskip("datasets")
    import base64
    import io
    import lzma
    import tarfile

    from cuekeep.tracking.records import read_jsonl
    root = tmp_path / "dry"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", "E015", "--root", str(root)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=1200, env=env)
    assert r.returncode == 0 and "DRY RUN OK: E015" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    e15 = root / "runs" / "E015-image-need-by-step-and-layer"
    maps = read_jsonl(e15 / "map" / "results.jsonl")[0]
    dstp = read_jsonl(e15 / "dstp" / "results.jsonl")[0]
    assert len(maps) == len(dstp) == 3 and all(r["eligible"] for r in maps + dstp)
    cpu = not torch.cuda.is_available()
    for r in maps:
        assert r["T"] == 16 and r["n_layers"] == 4 and (r["argmax_agreement"] == 1.0 or not cpu)
        names = [p["pass"] for p in r["passes"]]
        assert names[:2] == ["unmasked-again", "null"] and len(names) == 2 + 4 * 6   # t in 0, 4, 8, 12 x 6 layer sets
        again = next(p for p in r["passes"] if p["pass"] == "unmasked-again")
        assert again["kl_all"] == 0.0 or not cpu
    profs = {}
    with gzip.open(e15 / "map" / "profiles.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            profs[d["id"]] = d["profiles"]
    for pid, pr in profs.items():
        for t in (4, 8, 12):
            bins = pr[f"img@{t}/all"]
            assert all(b == 0.0 for b in bins[:t // 4]) or not cpu, (pid, t, bins)
        assert any(b > 0 for b in pr["img@4/all"][1:])
    for r in dstp:
        names = [p["pass"] for p in r["passes"]]
        assert names == ["fastv33", "dstp", "fastv-matched", "dstp-early", "dstp-late", "dstp-random0", "dstp-random1",
                         "sched4", "sched8"]
        by = {p["pass"]: p for p in r["passes"]}
        assert by["fastv-matched"]["vis"] == pytest.approx(by["dstp"]["vis"], abs=1.0 / r["n_vis"] + 1e-6)
        assert by["dstp-early"]["windows_applied"] + by["dstp-late"]["windows_applied"] == by["dstp"]["windows_applied"]
        assert by["dstp-random0"]["windows_applied"] <= by["dstp"]["dstp_triggers"]
    s = json.loads((e15 / "analysis" / "summary.json").read_text())
    assert s["gate/n_map"] == 3 and isinstance(s["gate/pass"], bool) and "gate/repair" in s
    assert s["gate/flag_nondeterministic"] is False or not cpu

    out = tmp_path / "report.txt"
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "report", "E015", "--out", str(out)], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=300, env={**env, "CUEKEEP_RUNS": str(root / "runs")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    payload = "".join(line for line in out.read_text().splitlines() if not line.startswith("#"))
    names = tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(payload)))).getnames()
    base = "runs/E015-image-need-by-step-and-layer"
    assert {f"{base}/map/results.jsonl", f"{base}/dstp/results.jsonl", f"{base}/analysis/analysis.md"} <= set(names)
    assert not any(n.endswith(".gz") for n in names)


def test_e015_problem_with_an_answer(adapter, prompt):
    """One finished trace with </think> at step 15: the map's answer cells exist, hiding the image only from the
    answer leaves all thinking steps unchanged, and the dstp condition adds fastv-matched right after dstp."""
    import importlib.util

    from cuekeep.conditions.runner import think_close_id
    spec = importlib.util.spec_from_file_location(
        "e015_run", REPO_ROOT / "experiments" / "E015-image-need-by-step-and-layer" / "run.py")
    e15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e15)
    close = think_close_id(adapter)
    assert close is not None
    inp, sp, P = prompt
    ids, _ = _decode(adapter, inp)
    ids = [t if t != close else ids[0] for t in ids]
    ids[15] = close                                                               # thinking 0-14, answer 16-23
    from cuekeep.data.synthetic import load_synthetic
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    tr = {"id": "x", "item": {"image": s["image"], "question": s["question"]}, "tokens": ids, "T": N, "hit_cap": False}
    cfg = {"times": [0, 4, 8], "layer_sets": {"all": [0, 1], "high": [0.6667, 1]}, "local_window": 4,
           "dstp": {"keep_ratio": 0.25, "k_layer": 2, "tau": 1.01, "window": 3, "split": 10, "random_seeds": 2},
           "schedule": [4], "profile_bin": 4}
    row, prof = e15.run_problem(adapter, cfg, "tf_map", tr, close, 0, ("null",))
    by = {p["pass"]: p for p in row["passes"]}
    assert row["think_end"] == 15 and row["finished"] and row["settings"]["times"] == [0, 4, 8]
    assert set(by) == {"unmasked-again", "null"} | {f"img@{t}/{ls}" for t in ("0", "4", "8", "answer")
                                                      for ls in ("all", "high")}
    assert by["img@answer/all"]["t"] == 16 and by["img@answer/all"]["n_ans"] == 8
    assert by["img@answer/all"]["kl_seg"] == {"0-64": 0.0}                       # thinking untouched
    assert by["img@0/all"]["kl_ans"] > 0 and by["img@0/all"]["dlogp_ans"] is not None
    assert all(v == 0.0 for v in prof["profiles"]["img@8/all"][:2])               # bins of steps 0-7
    ref = by["img@0/all"]                                                         # G16's denominator, same steps
    assert set(ref["kl_from"]) == {"0", "4", "8"} and set(by["null"]["kl_from"]) == {"0", "4", "8"}
    assert ref["kl_from"]["0"] == ref["kl_think_after"] and "kl_from" not in by["img@4/all"]
    assert by["img@4/all"]["kl_think_after"] > 0 and by["null"]["kl_from"]["4"] < 1e-6
    row, _ = e15.run_problem(adapter, cfg, "tf_dstp", tr, close, 0, ())
    names = [p["pass"] for p in row["passes"]]
    assert names == ["fastv33", "dstp", "fastv-matched", "dstp-early", "dstp-late", "dstp-random0", "dstp-random1",
                     "sched4"]
    by = {p["pass"]: p for p in row["passes"]}
    assert by["dstp"]["dstp_triggers"] == 6 and by["dstp-early"]["windows_applied"] == 3   # starts 1, 5, 9 < 10
    assert by["fastv-matched"]["vis"] == pytest.approx(by["dstp"]["vis"], abs=1.0 / row["n_vis"] + 1e-9)
    assert by["dstp"]["vis"] > by["fastv33"]["vis"] and by["dstp"]["kl_all"] != by["fastv33"]["kl_all"]
    assert row["settings"]["split"] == 10 and row["settings"]["schedule"] == [4]


def test_e015_reads_g11_beside_e013_not_under_the_current_runs_folder(tmp_path, monkeypatch):
    """`./ck smoke` points CUEKEEP_RUNS at its own folder, but E013's recorded `runs/...` source must still be read from
    the runs folder that holds E013 (a bug that the smoke check on the tiny model found on 2026-12-17)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "e015_run_b", REPO_ROOT / "experiments" / "E015-image-need-by-step-and-layer" / "run.py")
    e15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e15)
    monkeypatch.setenv("CUEKEEP_RUNS", str(tmp_path / "elsewhere"))
    src = tmp_path / "real" / "E013-x" / "full"
    assert e15.beside(src, "runs/E010-no-image-control/full") == tmp_path / "real" / "E010-no-image-control" / "full"
    assert e15.beside(src, str(tmp_path / "abs")) == tmp_path / "abs"
