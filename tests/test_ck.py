"""./ck: fixed run folders, resuming, the scheduler, stop, status and the report (no model, takes seconds).

A dummy experiment (written into tmp_path) stands in for E011. Its runner writes one row per item, can crash at
a chosen item, and can sleep so that a run in the background can be stopped. Every run goes to a temporary
CUEKEEP_RUNS."""
import base64
import gzip
import io
import json
import lzma
import os
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
import yaml

from cuekeep.tracking import REPO_ROOT, Run, RunConfigChanged, RunLocked
from cuekeep.tracking.records import append_jsonl_gz, read_jsonl, read_jsonl_gz, repair

RUNNER = '''
import os, time
from cuekeep.tracking.records import append_jsonl, read_jsonl

def main(cfg, run):
    c = cfg["condition"]
    done = {r["id"] for r in read_jsonl(run.dir / "results.jsonl")[0]}
    (run.dir / "run_config.json").write_text('{"n_items": 4, "model_id": "dummy", "condition": {"name": "%s"}}' % c)
    run.update_attempt(loaded="now")
    for i in range(4):
        iid = f"i{i}"
        if iid in done:
            continue
        if c == cfg.get("crash_condition") and iid == cfg.get("crash_at") and not os.path.exists(cfg["fixed_flag"]):
            raise RuntimeError("boom at " + iid)
        time.sleep(cfg.get("sleep_s", 0))
        append_jsonl(run.dir / "results.jsonl", {"id": iid, "attempt": run.attempt, "correct": True})
        # The scheduler stop test needs a worker that is definitely still live after
        # its first completed item.  Keep this test hook out of later attempts so a
        # normal resume, with the unchanged config, can finish immediately.
        hold = cfg.get("hold_after_first_flag")
        if i == 0 and run.attempt == 1 and hold:
            (run.dir / "test_hold.ready").write_text("ready")
            while os.path.exists(hold):
                time.sleep(0.01)
    return {"n": 4}
'''


@pytest.fixture
def exp(tmp_path):
    d = tmp_path / "experiments" / "E998-sched"
    d.mkdir(parents=True)
    (d / "run.py").write_text(RUNNER)
    cfg = {"device": "cpu", "allow_cpu": True, "seed": 0,
           "conditions": {"a": {"kind": "full"}, "b": {"kind": "full"}, "c": {"kind": "full"}},
           "run_conditions": ["a", "b", "c"], "after": {"c": ["b"]}, "jobs": 2,
           "crash_condition": "b", "crash_at": "i2", "fixed_flag": str(tmp_path / "fixed"), "sleep_s": 0}
    (d / "config.gate.yaml").write_text(yaml.safe_dump(cfg))
    runs = tmp_path / "runs"
    return {"cfg": d / "config.gate.yaml", "runs": runs, "dir": runs / "E998-sched", "tmp": tmp_path,
            "env": {**os.environ, "CUEKEEP_RUNS": str(runs), "CK_POLL_S": "0.2",
                    "PYTHONPATH": str(REPO_ROOT / "src")}}


def ck(exp, *args, check=None):
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", *args], cwd=REPO_ROOT, env=exp["env"],
                       capture_output=True, text=True, timeout=300)
    if check is not None:
        assert r.returncode == check, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def rows(d):
    return read_jsonl(d / "results.jsonl")[0]


def test_failure_then_fix_resumes_in_the_same_folders(exp):
    r = ck(exp, "run", str(exp["cfg"]), "--foreground", check=1)
    assert "b: FAILED" in r.stdout and "boom at i2" in r.stdout
    assert "c: not started, because it runs after b failed" in r.stdout
    assert [x["id"] for x in rows(exp["dir"] / "b")] == ["i0", "i1"]
    assert json.loads((exp["dir"] / "b" / "meta.json").read_text())["status"] == "failed"
    st = ck(exp, "status", str(exp["cfg"]), check=0).stdout
    assert "| b | failed | 2/4 |" in st and "boom at i2" in st and "./ck run E998 resumes" in st

    Path(exp["tmp"] / "fixed").touch()                                     # "fix the bug" and run the same command
    r = ck(exp, "run", str(exp["cfg"]), "--foreground", check=0)
    assert "a: already finished (4/4)" in r.stdout and "every condition done" in r.stdout
    b = rows(exp["dir"] / "b")
    assert [x["id"] for x in b] == ["i0", "i1", "i2", "i3"] and [x["attempt"] for x in b] == [1, 1, 2, 2]
    meta = json.loads((exp["dir"] / "b" / "meta.json").read_text())
    assert meta["status"] == "ok" and [x["status"] for x in meta["attempts"]] == ["failed", "ok"]
    assert sorted(p.name for p in exp["dir"].iterdir() if not p.name.startswith("_")) == ["a", "b", "c"]
    log = (exp["dir"] / "b" / "run.log").read_text()
    assert log.count("===== ") == 2 and "boom at i2" in log                # both attempts, one log
    assert not (exp["dir"] / "b" / ".lock").exists()


def test_a_config_the_runner_cannot_run_is_refused_before_anything_starts(exp):
    cfg = yaml.safe_load(exp["cfg"].read_text())
    cfg["conditions"]["b"] = {"kind": "dstp", "keep_ratio": 0.33}
    cfg["forced_close"] = {"budget": 8}
    exp["cfg"].write_text(yaml.safe_dump(cfg))
    r = ck(exp, "run", str(exp["cfg"]), "--foreground", check=2)
    assert "forced_close does not support DSTP" in r.stderr and "nothing was started" in r.stderr
    assert not exp["dir"].exists() or not any(p.name in ("a", "b", "c") for p in exp["dir"].iterdir())


def test_changed_config_is_refused_until_fresh(exp):
    ck(exp, "run", str(exp["cfg"]), "--foreground", check=1)                 # b stops at i2
    r = ck(exp, "run", str(exp["cfg"]), "--foreground", "--only", "b", "--set", "sleep_s=0.01", check=1)
    assert "b: REFUSED" in r.stdout and "sleep_s: 0 -> 0.01" in r.stdout and "--fresh" in r.stdout
    assert len(rows(exp["dir"] / "b")) == 2                                   # nothing mixed in
    r = ck(exp, "run", str(exp["cfg"]), "--foreground", "--only", "a", "--set", "sleep_s=0.01", check=0)
    assert "finished with a different config" in r.stdout                    # done runs are kept, with a note

    Path(exp["tmp"] / "fixed").touch()
    r = ck(exp, "run", str(exp["cfg"]), "--foreground", "--fresh", "b", "--set", "sleep_s=0.01", "--only", "b", check=0)
    old = [p for p in exp["dir"].iterdir() if p.name.startswith("b.old-")]
    assert len(old) == 1 and len(rows(old[0])) == 2                            # the old attempt is kept aside
    assert [x["attempt"] for x in rows(exp["dir"] / "b")] == [1, 1, 1, 1]


def test_background_run_stop_and_resume(exp):
    # Hold attempt 1 directly after its first result.  Waiting only for a row used
    # to race the two extra CLI invocations below against the remaining work.
    hold = Path(exp["tmp"] / "hold-after-first")
    hold.touch()
    cfg = yaml.safe_load(exp["cfg"].read_text())
    cfg["hold_after_first_flag"] = str(hold)
    exp["cfg"].write_text(yaml.safe_dump(cfg))
    d = exp["dir"] / "a"
    try:
        r = ck(exp, "run", str(exp["cfg"]), "--only", "a", "--set", "crash_condition=none", check=0)
        assert "started in the background" in r.stdout
        ready = d / "test_hold.ready"
        deadline = time.time() + 60
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.2)
        assert ready.exists(), "worker did not reach the post-item test hold"
        assert len(rows(d)) == 1
        assert "| a | running |" in ck(exp, "status", str(exp["cfg"]), check=0).stdout
        r = ck(exp, "run", str(exp["cfg"]), "--only", "b", check=2)          # one scheduler per experiment
        assert "already being run by ./ck" in r.stderr
        ck(exp, "stop", str(exp["cfg"]), check=0)
        st = ck(exp, "status", str(exp["cfg"]), check=0).stdout
        assert "| a | stopped |" in st and "./ck run E998 resumes" in st
        assert len(rows(d)) == 1
        hold.unlink()
        r = ck(exp, "run", str(exp["cfg"]), "--only", "a", "--set", "crash_condition=none", "--foreground", check=0)
        assert [x["id"] for x in rows(d)] == ["i0", "i1", "i2", "i3"]
        assert json.loads((d / "meta.json").read_text())["attempts"][0]["status"] == "stopped"
    finally:
        hold.unlink(missing_ok=True)
        ck(exp, "stop", str(exp["cfg"]), check=0)


def test_report_is_one_decodable_file_without_gz(exp):
    Path(exp["tmp"] / "fixed").touch()
    ck(exp, "run", str(exp["cfg"]), "--foreground", check=0)
    (exp["dir"] / "a" / "steps.jsonl.gz").write_bytes(gzip.compress(b'{"id": "i0"}\n'))
    (exp["dir"] / "20261127-131231-a").mkdir()                             # an older timestamped folder
    ((exp["dir"] / "20261127-131231-a") / "results.jsonl").write_text("{}\n")
    out = exp["tmp"] / "report.txt"
    ck(exp, "report", str(exp["cfg"]), "--out", str(out), check=0)
    text = out.read_text()
    assert text.startswith("# encode_dir.sh archive\n") and "# | a | done | 4/4 |" in text
    payload = "".join(l for l in text.splitlines() if not l.startswith("#"))
    tar = tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(payload))))
    names = tar.getnames()
    assert "report/REPORT.md" in names and "runs/E998-sched/b/results.jsonl" in names
    assert "runs/E998-sched/b/run.log" in names and "runs/E998-sched/a/meta.json" in names
    assert not any(n.endswith(".gz") or "20261127" in n or n.endswith(".lock") for n in names)
    # the same bytes through the decode script's pipeline (grep -v '^#' | base64 -d | xz -d | tar -t)
    r = subprocess.run(f"grep -v '^#' {out} | base64 -d | xz -d | tar -tf -", shell=True, capture_output=True, text=True)
    if r.returncode == 0:
        assert "report/REPORT.md" in r.stdout


# ----------------------------------------------------------------------------- Run folders and records

def test_named_run_reopens_and_records_attempts(tmp_path):
    cfg = {"seed": 1, "x": {"y": 2}}
    with pytest.raises(RuntimeError):
        with Run("E999", cfg, name="full", root=tmp_path) as run:
            run.log(step=0)
            raise RuntimeError("crash")
    with Run("E999", {**cfg, "gate_override": {"reason": "differs, ignored"}}, name="full", root=tmp_path) as run:
        assert run.attempt == 2
        run.finish({"ok": 1})
    meta = json.loads((tmp_path / "E999" / "full" / "meta.json").read_text())
    assert meta["status"] == "ok" and [a["status"] for a in meta["attempts"]] == ["failed", "ok"]
    assert "crash" in meta["attempts"][0]["error"]
    with pytest.raises(RunConfigChanged, match="x.y: 2 -> 3"):
        Run("E999", {"seed": 1, "x": {"y": 3}}, name="full", root=tmp_path)


def test_a_live_lock_blocks_a_second_process(tmp_path):
    with Run("E999", {"a": 1}, name="full", root=tmp_path) as run:
        with pytest.raises(RunLocked):
            Run("E999", {"a": 1}, name="full", root=tmp_path)                # this process holds it
        run.finish({})
    (tmp_path / "E999" / "full" / ".lock").write_text(json.dumps({"host": socket.gethostname(), "pid": 2**22 + 7}))
    with Run("E999", {"a": 1}, name="full", root=tmp_path) as run:          # a dead holder is taken over
        run.finish({})


def test_readers_stop_at_a_half_written_record_and_repair_trims(tmp_path):
    j = tmp_path / "results.jsonl"
    j.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "x": [1, 2')
    recs, clean = read_jsonl(j)
    assert [r["id"] for r in recs] == ["a", "b"] and not clean
    assert repair(j, {"a", "b"}) and read_jsonl(j) == ([{"id": "a"}, {"id": "b"}], True)

    g = tmp_path / "tokens.jsonl.gz"
    for i in ("a", "b", "c"):
        append_jsonl_gz(g, {"id": i, "tokens": [1, 2]})
    whole = g.read_bytes()
    g.write_bytes(whole + gzip.compress(b'{"id": "d", "tokens": [1, 2, 3]}\n')[:-12])   # a member cut short
    recs, clean = read_jsonl_gz(g)
    assert [r["id"] for r in recs][:3] == ["a", "b", "c"] and not clean
    repair(g, {"a", "b"})                                                    # c finished its .gz but not its row
    assert read_jsonl_gz(g) == ([{"id": "a", "tokens": [1, 2]}, {"id": "b", "tokens": [1, 2]}], True)
    assert repair(g, {"a", "b"}) == 0                                        # already clean: untouched


def test_smoke_problems_where_and_expect():
    """`./ck smoke` passes only when each condition has a row matching `where` and every such row has the `expect`
    values. Rows outside `where` (here: traces that finished, so nothing was forced closed) are not judged."""
    from cuekeep.cli import smoke_problems
    exp = {"forced_parsed": True, "forced_hit_budget": False}
    ok = {"condition": "img-f0", "id": "a", "forced": True, "forced_parsed": True, "forced_hit_budget": False}
    fin = {"condition": "img-f0", "id": "b", "forced": False, "forced_parsed": None, "forced_hit_budget": None}
    fv = {**ok, "condition": "fastv33"}
    assert smoke_problems([ok, fin, fv], exp, ["img-f0", "fastv33"], {"forced": True}) == []
    bad = smoke_problems([ok, fin, {**fv, "forced_hit_budget": True}], exp, ["img-f0", "fastv33"], {"forced": True})
    assert len(bad) == 1 and bad[0].startswith("fastv33 a: forced_hit_budget=True")
    none = smoke_problems([ok, {**fv, "forced": False}], exp, ["img-f0", "fastv33"], {"forced": True})
    assert none == ["fastv33: no finished items with forced=True"]
    assert smoke_problems([], {}, ["full"]) == ["full: no finished items"]


def test_a_second_scheduler_is_allowed_for_another_prefix_only(exp):
    """G11's two arms (--prefix vd- / vo-) write different folders, so they may run at the same time."""
    cfg = yaml.safe_load(exp["cfg"].read_text())
    hold = exp["tmp"] / "hold"
    hold.write_text("")
    cfg["hold_after_first_flag"] = str(hold)
    exp["cfg"].write_text(yaml.safe_dump(cfg))
    run = [str(exp["cfg"]), "--only", "a", "--set", "crash_condition=none"]
    try:
        ck(exp, "run", *run, "--prefix", "x-", check=0)
        deadline = time.time() + 60
        while not (exp["dir"] / "x-a" / "test_hold.ready").exists() and time.time() < deadline:
            time.sleep(0.2)
        assert (exp["dir"] / "x-a" / "test_hold.ready").exists()
        r = ck(exp, "run", *run, "--prefix", "x-", check=2)
        assert "already being run by ./ck" in r.stderr
        r = ck(exp, "run", *run, "--prefix", "y-", check=0)
        assert "started in the background" in r.stdout
        while not (exp["dir"] / "y-a" / "test_hold.ready").exists() and time.time() < deadline:
            time.sleep(0.2)
        assert (exp["dir"] / "y-a" / "test_hold.ready").exists()
        ck(exp, "stop", str(exp["cfg"]), check=0)                       # stops both
        st = ck(exp, "status", str(exp["cfg"]), check=0).stdout
        assert "| x-a | stopped |" in st and "| y-a | stopped |" in st
    finally:
        hold.unlink(missing_ok=True)
        ck(exp, "stop", str(exp["cfg"]), check=0)
