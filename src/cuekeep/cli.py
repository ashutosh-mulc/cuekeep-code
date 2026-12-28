"""./ck runs the CueKeep experiments (cuda is required).

    ./ck check                 after every `git pull`: tests, then a dry run of E011 and E012 on the tiny model
    ./ck run E011              start every condition of E011 in the background, or resume where it stopped
    ./ck status [E011]         per condition: done, running, stopped or failed, items done, last update
    ./ck log E011 dstp         follow one condition's log (without a condition, the scheduler's log)
    ./ck stop E011             stop the scheduler and its conditions (finished items are kept)
    ./ck analyze E011          the gate verdict from the finished conditions (`./ck run` also does it at the end)
    ./ck report E011 E012      one text file to paste back to the laptop
    ./ck dryrun E011           the whole pipeline on a tiny random model, in a temporary folder
    ./ck smoke E013            a few items on the real model before a long run (needs a smoke block)

Run folders have fixed names, runs/<experiment>/<condition>/. Running the same command again resumes: items
already in results.jsonl are kept and the rest run. If the config changed since the first attempt the run
refuses to mix the two. --fresh moves the old folder aside (to <name>.old-<time>) and starts over.

How a run flows: this file schedules and reports. Each condition runs in its own process (ck worker), which
calls experiments/<E###>/run.py, which calls cuekeep/conditions/runner.py, which runs the model with the masks
in cuekeep/conditions/masking.py."""

from __future__ import annotations

import argparse
import base64
import io
import json
import lzma
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

import yaml

from .tracking import REPO_ROOT, Run, RunConfigChanged, RunLocked, check_gates, load_config, load_gates, runs_root
from .tracking.run import (
    _normal,
    config_diff,
    git_state,
    lock_holder,
    pid_alive,
    read_json,
    resolve_device,
    seed_everything,
)

EXPERIMENTS = REPO_ROOT / "experiments"
POLL_S = float(os.environ.get("CK_POLL_S", 5))


# ----------------------------------------------------------------------------- small helpers


def die(msg: str, code: int = 2) -> None:
    print(f"ck: {msg}", file=sys.stderr)
    sys.exit(code)


def show(p: Path) -> str:
    """A path as the user would type it: relative to the repo when inside it."""
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def ago(t: float | None) -> str:
    """A time stamp as a short age such as "5 min ago"."""
    if not t:
        return "-"
    s = time.time() - t
    if s < 90:
        return f"{s:.0f} s ago"
    if s < 5400:
        return f"{s / 60:.0f} min ago"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h ago"
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")


def count_lines(path: Path) -> int:
    try:
        with open(path, "rb") as fh:
            return sum(1 for line in fh if line.strip())
    except FileNotFoundError:
        return 0


def find_config(arg: str, tier: str = "gate") -> Path:
    """'E011', 'E011-counterfactual-chart-pairs' or a path to a config file."""
    p = Path(arg)
    if p.suffix in (".yaml", ".yml"):
        if not p.exists():
            die(f"no config file {arg}")
        return p.resolve()
    matches = sorted(d for d in EXPERIMENTS.glob(f"{arg}*") if d.is_dir())
    if len(matches) != 1:
        known = ", ".join(d.name.split("-")[0] for d in sorted(EXPERIMENTS.glob("E*")) if d.is_dir())
        die(f"{arg!r} matches {len(matches)} experiments; use one of: {known}")
    cfg = matches[0] / f"config.{tier}.yaml"
    if not cfg.exists():
        die(f"{matches[0].name} has no config.{tier}.yaml")
    return cfg


def experiment_name(arg: str) -> str:
    """The experiment's folder name, given a short id such as E011 or a path to a config file."""
    p = Path(arg)
    if p.suffix in (".yaml", ".yml"):
        return p.resolve().parent.name
    matches = [d.name for d in EXPERIMENTS.glob(f"{arg}*") if d.is_dir()]
    if len(matches) == 1:
        return matches[0]
    if (runs_root() / arg).is_dir():
        return arg
    die(f"{arg!r} matches {len(matches)} experiments")


def load_runner(cfg_path: Path, cfg: dict[str, object]):
    """Import the experiment's run.py from its folder."""
    import importlib.util

    runner = cfg_path.parent / cfg.get("runner", "run.py")
    if not runner.exists():
        die(f"no runner at {runner}")
    spec = importlib.util.spec_from_file_location(f"{cfg_path.parent.name.replace('-', '_')}_runner", runner)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- state of a run folder


def run_state(d: Path) -> dict[str, object]:
    """state: not started | starting | running | done | stopped | failed, with items done / total."""
    meta = read_json(d / "meta.json")
    rc = read_json(d / "run_config.json") or {}
    files = [d / f for f in ("results.jsonl", "run.log", "meta.json")]
    updated = max((f.stat().st_mtime for f in files if f.exists()), default=None)
    out = {
        "dir": d,
        "done": count_lines(d / "results.jsonl"),
        "total": rc.get("n_items"),
        "updated": updated,
        "error": None,
        "hours": None,
        "attempts": 0,
    }
    if meta is None:
        if not d.exists():
            out["state"] = "not started"
        elif updated and time.time() - updated < 300:
            out["state"] = "starting"
        else:
            out["state"] = "failed"
            out["error"] = "the process ended before the run started; see the log"
        return out
    out["attempts"] = len(meta.get("attempts") or [])
    out["hours"] = (meta.get("seconds") or 0) / 3600 if meta.get("status") != "running" else None
    status = meta.get("status")
    if status == "ok":
        out["state"] = "done"
    elif status == "running":
        out["state"] = "running" if lock_holder(d) else "stopped"
        if out["state"] == "stopped":
            out["error"] = "the process is gone (killed, or the machine restarted)"
    else:
        out["state"] = status or "unknown"
        out["error"] = (meta.get("error") or "").splitlines()[0][:160] if meta.get("error") else None
    return out


def schedulers(exp: str) -> list[dict[str, object]]:
    """Live `./ck run` schedulers for this experiment."""
    out = []
    for f in sorted((runs_root() / exp / "_scheduler").glob("*.json")):
        s = read_json(f) or {}
        if s.get("host") != socket.gethostname():
            continue
        if pid_alive(s.get("pid")):
            out.append(s)
        else:
            f.unlink(missing_ok=True)  # left behind by a scheduler that was killed
    return out


# ----------------------------------------------------------------------------- gates


def gate_reason(cfg: dict[str, object], override: str | None) -> str | None:
    """None if the required gates have passed in the ledger. A gate still pending in the ledger counts as
    passed if its experiment's analysis here computed gate/pass true (the server cannot update the ledger).
    Otherwise --override-gates REASON is needed. Returns the reason recorded in each run's config."""
    required = cfg.get("requires_gates") or []
    gates = load_gates()
    if not check_gates(required, gates):
        return None
    notes, blocking = [], []
    for g in required:
        info = gates.get(g) or {}
        if info.get("status") in ("passed", "waived"):
            continue
        exp = info.get("experiment")
        adir = runs_root() / exp / "analysis" if exp else None
        s = read_json(adir / "summary.json") if adir else None
        acfg = yaml.safe_load((adir / "config.yaml").read_text()) if adir and (adir / "config.yaml").exists() else {}
        if s and s.get("gate/pass") is True and (acfg.get("gate") or {}).get("id") == g:
            notes.append(f"{g}: gate/pass true in {show(adir)} (the ledger is updated on the laptop)")
        else:
            verdict = f", verdict {s.get('gate/verdict')}" if s else ""
            blocking.append(
                f"{g} ({info.get('title', '')}): {info.get('status', 'pending')} in the ledger, "
                f"and no passing analysis in runs/{exp}/analysis{verdict}"
            )
    if blocking and not override:
        die(
            "held by gates that have not passed:\n  "
            + "\n  ".join(blocking)
            + '\nRun the gate first, or pass --override-gates "REASON" (the reason is recorded in every run).'
        )
    reason = "; ".join(notes + ([f"override: {override} (blocking: {'; '.join(blocking)})"] if blocking else []))
    print(f"[gates] {reason}")
    return reason


# ----------------------------------------------------------------------------- ck run (the scheduler)


def cmd_run(a) -> None:
    """`./ck run`: check the config and the gates, then start the scheduler in the background (or run it here with
    --foreground)."""
    cfg_path = find_config(a.experiment, a.tier)
    cfg = load_config(cfg_path, a.set)
    exp = cfg_path.parent.name
    defined = cfg.get("conditions") or {}
    if not defined:
        die(f"{exp} has no `conditions`; run it with: python scripts/run.py {show(cfg_path)}")
    conds = a.only or cfg.get("run_conditions") or []
    bad = [c for c in conds if c not in defined]
    if not conds or bad:
        die(f"unknown conditions {bad}; {exp} defines: {', '.join(defined)}")
    from .conditions.runner import unsupported

    problems = [p for c in conds if (p := unsupported(cfg, {**(defined[c] or {}), "name": c}))]
    if problems:
        die("this config cannot run as it is (nothing was started):\n  " + "\n  ".join(problems))
    mine = {f"{a.prefix}{c}" for c in conds}  # a second scheduler is fine only for other folders (another --prefix)
    live = [
        x
        for x in schedulers(exp)
        if x.get("pid") != os.getpid()
        and (x.get("prefix", a.prefix) == a.prefix or mine & set(x.get("conditions") or []))
    ]
    if live:
        die(
            f"{exp} is already being run by ./ck (pid {', '.join(str(x['pid']) for x in live)}, started "
            f"{live[0].get('started')}). Watch it: ./ck status {exp.split('-')[0]}. To change what runs, "
            f"./ck stop {exp.split('-')[0]} first; finished items are kept."
        )
    reason = gate_reason(cfg, a.override_gates)
    jobs = a.jobs or int(cfg.get("jobs") or 1)
    after = {c: list((cfg.get("after") or {}).get(c) or []) for c in conds}
    exp_runs = runs_root() / exp
    exp_runs.mkdir(parents=True, exist_ok=True)

    if not a.foreground:
        log = exp_runs / "_scheduler.log"
        cmd = [sys.executable, "-m", "cuekeep.cli", *a.argv, "--foreground"]
        start = log.stat().st_size if log.exists() else 0
        with open(log, "a") as fh:
            p = subprocess.Popen(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=REPO_ROOT,
                env=child_env(a.gpus),
                start_new_session=True,
            )
        time.sleep(3)
        if p.poll() is not None:  # it ended at once: show its output here, not only in the log
            with open(log) as fh:
                fh.seek(start)
                print(fh.read()[-3000:])
            if p.returncode != 0:
                die(f"the scheduler stopped at once (exit {p.returncode}); the output above is from {show(log)}", 1)
            return
        short = exp.split("-")[0]
        print(
            f"{exp}: started in the background (pid {p.pid}); it keeps running if you log out.\n"
            f"  conditions: {describe_plan(conds, after, a.prefix)}, {jobs} at a time\n"
            f"  progress:   ./ck status {short}\n"
            f"  logs:       ./ck log {short} <condition>    (scheduler: {show(log)})\n"
            f"  stop:       ./ck stop {short}    (finished items are kept; ./ck run {short} resumes)"
        )
        return
    schedule(a, cfg_path, cfg, exp, conds, after, jobs, reason)


def describe_plan(conds: list[str], after: dict[str, list[str]], prefix: str) -> str:
    return ", ".join(f"{prefix}{c}" + (f" (after {', '.join(after[c])})" if after.get(c) else "") for c in conds)


def child_env(gpus: str | None) -> dict[str, str]:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    return env


def schedule(
    a,
    cfg_path: Path,
    cfg: dict[str, object],
    exp: str,
    conds: list[str],
    after: dict[str, list[str]],
    jobs: int,
    reason: str | None,
) -> None:
    """Start conditions as their dependencies finish, `jobs` at a time. The first one starts alone and the
    rest wait until it has loaded the model, so parallel jobs never download the same files at once."""
    exp_runs = runs_root() / exp
    names = {c: f"{a.prefix}{c}" for c in conds}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    sched_file = exp_runs / "_scheduler" / f"{os.getpid()}.json"
    sched_file.parent.mkdir(parents=True, exist_ok=True)
    sched_file.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started": stamp,
                "conditions": list(names.values()),
                "prefix": a.prefix,
                "argv": a.argv,
            }
        )
    )
    env = child_env(a.gpus)
    git = git_state()
    print(
        f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} ck run {exp}: {describe_plan(conds, after, a.prefix)}; "
        f"{jobs} at a time; commit {git['git_sha'][:7]}{' with local changes' if git['git_dirty'] else ''}; "
        f"GPUs {env.get('CUDA_VISIBLE_DEVICES', 'all')}",
        flush=True,
    )

    state: dict[str, str] = {}
    for c in conds:
        d = exp_runs / names[c]
        if a.fresh and (a.fresh == ["all"] or c in a.fresh) and d.exists():
            if lock_holder(d):
                die(f"{names[c]} is running; stop it before --fresh")
            moved = d.with_name(f"{d.name}.old-{stamp}")
            d.rename(moved)
            print(f"[ck] --fresh: moved {show(d)} to {show(moved)}")
        st = run_state(d)
        if st["state"] == "done":
            state[c] = "done"
            print(f"[ck] {names[c]}: already finished ({st['done']}/{st['total']}), skipping", flush=True)
            changed = finished_config_changes(d, cfg_path, a.set, c, a.prefix)
            if changed:
                print(
                    f"[ck]   note: it finished with a different config ({'; '.join(changed[:5])}). "
                    f"To rerun it with this one: --fresh {c}",
                    flush=True,
                )
        elif st["state"] in ("running",):
            state[c] = "elsewhere"
            print(f"[ck] {names[c]}: already running in another process, not starting it here", flush=True)
        else:
            state[c] = "todo"
    for c in conds:  # a condition built on a rerun one is now out of date
        for dep in after[c]:
            if a.fresh and (a.fresh == ["all"] or dep in a.fresh) and state.get(c) == "done":
                print(
                    f"[ck] note: {names[c]} was made from the old {a.prefix}{dep}; add --fresh {c} to redo it too",
                    flush=True,
                )
    for c in conds:  # dependencies outside this run must already be finished
        for dep in after[c]:
            if dep not in state:
                state[dep] = "done" if run_state(exp_runs / f"{a.prefix}{dep}")["state"] == "done" else "missing"

    running: dict[str, tuple[subprocess.Popen, float]] = {}
    warm = False

    def stop_children(*_):
        """Stop every condition process and exit. Finished items are kept."""
        for p, _t in running.values():
            p.terminate()
        for p, _t in running.values():
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        print(f"[ck] stopped; finished items are kept. Resume with: ./ck run {exp.split('-')[0]}", flush=True)
        sched_file.unlink(missing_ok=True)
        sys.exit(130)

    signal.signal(signal.SIGTERM, stop_children)
    try:
        while True:
            for c, (p, t0) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    if not warm:
                        meta = read_json(exp_runs / names[c] / "meta.json") or {}
                        last = (meta.get("attempts") or [{}])[-1]
                        warm = bool(last.get("loaded")) and last.get("pid") == p.pid
                    continue
                del running[c]
                st = run_state(exp_runs / names[c])
                ok = rc == 0 and st["state"] == "done"
                state[c] = "done" if ok else "failed"
                warm = warm or ok
                mins = (time.time() - t0) / 60
                if ok:
                    msg = f"ok ({st['done']}/{st['total']} items)"
                elif rc == 3:  # the worker refused: config changed, or folder in use
                    tail = (exp_runs / names[c] / "run.log").read_text(errors="replace").strip().splitlines()
                    msg = "REFUSED:\n    " + "\n    ".join(tail[-8:])
                else:
                    msg = f"FAILED (exit {rc}): {st['error'] or 'see the log'}"
                print(
                    f"[ck] {names[c]}: {msg}, {mins:.0f} min. Log: {show(exp_runs / names[c] / 'run.log')}", flush=True
                )
            for c in conds:
                if state[c] == "todo" and any(
                    state.get(d) in ("failed", "skipped", "missing", "elsewhere") for d in after[c]
                ):
                    state[c] = "skipped"
                    why = ", ".join(f"{d} {state.get(d)}" for d in after[c])
                    print(f"[ck] {names[c]}: not started, because it runs after {why}", flush=True)
            ready = [c for c in conds if state[c] == "todo" and all(state.get(d) == "done" for d in after[c])]
            slots = jobs - len(running)
            if not warm:
                slots = 0 if running else min(slots, 1)
            for c in ready[: max(0, slots)]:
                running[c] = (start_worker(a, cfg_path, exp_runs / names[c], c, reason, env), time.time())
                state[c] = "running"
            if not running and not ready:
                break
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        stop_children()
    sched_file.unlink(missing_ok=True)
    for c in conds:
        if state[c] == "todo":  # only possible with a cycle in `after`
            state[c] = "skipped"
            print(f"[ck] {names[c]}: not started; check `after` in the config for a cycle", flush=True)

    failed = [names[c] for c in conds if state[c] in ("failed", "skipped")]
    elsewhere = [names[c] for c in conds if state[c] == "elsewhere"]
    print(
        f"[ck] {exp}: finished; "
        + (f"not finished: {', '.join(failed)}" if failed else "every condition done")
        + (f"; still running in another process: {', '.join(elsewhere)}" if elsewhere else ""),
        flush=True,
    )
    planned = [f"{a.prefix}{c}" for c in cfg.get("run_conditions") or []]
    missing = [n for n in planned if run_state(exp_runs / n)["state"] != "done"]
    if cfg.get("gate") and missing and not failed:
        print(
            f"[ck] the gate analysis waits until all of run_conditions have finished; not yet: {', '.join(missing)}",
            flush=True,
        )
    if cfg.get("gate") and not failed and not missing:
        try:
            analyze(exp, cfg, write=True)
        except SystemExit:
            pass
        except Exception as e:  # the runs are fine, so report this and carry on
            print(f"[ck] analysis failed: {type(e).__name__}: {e}", flush=True)
    if failed:
        print(
            f"[ck] see why: ./ck status {exp.split('-')[0]}; after a fix, ./ck run {exp.split('-')[0]} resumes",
            flush=True,
        )
        sys.exit(1)


def finished_config_changes(d: Path, cfg_path: Path, sets: list[str], c: str, prefix: str) -> list[str]:
    """How the config a finished run used differs from the one this command would use (device aside)."""
    try:
        stored = yaml.safe_load((d / "config.yaml").read_text()) or {}
    except FileNotFoundError:
        return []
    new = load_config(cfg_path, [*sets, f"condition={c}"])
    new["run_prefix"] = prefix
    for k in ("device",):
        stored.pop(k, None)
        new.pop(k, None)
    return config_diff(_normal(stored), _normal(new))


def start_worker(a, cfg_path: Path, d: Path, c: str, reason: str | None, env: dict[str, str]) -> subprocess.Popen:
    """Start one condition in its own process, with its output in the condition's run.log."""
    d.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "cuekeep.cli",
        "worker",
        str(cfg_path),
        c,
        "--prefix",
        a.prefix,
        *[x for s in a.set for x in ("--set", s)],
    ]
    if reason:
        cmd += ["--override-gates", reason]
    git = git_state()
    with open(d / "run.log", "a") as fh:
        fh.write(
            f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} start {d.parent.name}/{d.name} on {socket.gethostname()}, "
            f"commit {git['git_sha'][:7]}{' with local changes' if git['git_dirty'] else ''}, "
            f"GPUs {env.get('CUDA_VISIBLE_DEVICES', 'all')} =====\n"
        )
    fh = open(d / "run.log", "a")
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=REPO_ROOT, env=env)
    fh.close()
    print(f"[ck] {d.name}: started (pid {p.pid}), log {show(d / 'run.log')}", flush=True)
    return p


def cmd_worker(a) -> None:
    """One condition in one process: open (or reopen) its folder and run the experiment's main(cfg, run)."""
    cfg_path = Path(a.config).resolve()
    exp = cfg_path.parent.name
    name = f"{a.prefix}{a.condition}"
    d = runs_root() / exp / name
    if (read_json(d / "meta.json") or {}).get("status") == "ok":
        print(f"[run] {name} already finished; nothing to do")
        return
    cfg = load_config(cfg_path, [*a.set, f"condition={a.condition}"])
    cfg["run_prefix"] = a.prefix
    if a.override_gates:
        cfg["gate_override"] = {"reason": a.override_gates}
    cfg["device"] = resolve_device(cfg)
    seed_everything(cfg.get("seed", 0))
    mod = load_runner(cfg_path, cfg)

    def on_term(*_):  # `ck stop` / kill: record "stopped", then exit
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_term)
    try:
        with Run(exp, cfg, name=name) as run:
            summary = mod.main(cfg, run) or {}
            run.finish(summary)
    except (RunConfigChanged, RunLocked) as e:
        print(f"[run] {e}", flush=True)
        sys.exit(3)
    keys = ("n", "accuracy", "hit_cap_rate", "mean_visible_visual_frac")
    print(
        f"[run] {name} finished: "
        + ", ".join(
            f"{k} {summary[k]:.3g}" if isinstance(summary.get(k), float) else f"{k} {summary.get(k)}"
            for k in keys
            if k in summary
        ),
        flush=True,
    )


# ----------------------------------------------------------------------------- status, log, stop


def status_lines(exp: str, tier: str = "gate") -> list[str]:
    """The status table of one experiment: the state, items done, time and note of each condition, and the verdict."""
    from .eval.gate_analysis import is_named_run

    exp_runs = runs_root() / exp
    cfg_path = EXPERIMENTS / exp / f"config.{tier}.yaml"
    cfg = load_config(cfg_path) if cfg_path.exists() else {}
    after = cfg.get("after") or {}
    order = {c: i for i, c in enumerate(cfg.get("run_conditions") or [])}
    named = sorted(
        (p.name for p in exp_runs.iterdir() if is_named_run(p)) if exp_runs.exists() else [],
        key=lambda n: (order.get(n.split("-", 1)[-1] if n not in order else n, len(order)), n),
    )
    planned = [c for c in (cfg.get("run_conditions") or []) if not any(n == c or n.endswith(f"-{c}") for n in named)]
    live = schedulers(exp)
    waiting = {n for s in live for n in s.get("conditions", [])}
    lines = [
        f"{exp}   ({show(exp_runs)})",
        "",
        "| condition | state | items | time | updated | note |",
        "|---|---|---|---|---|---|",
    ]
    states = {}
    for n in named + planned:
        st = run_state(exp_runs / n)
        state = st["state"]
        if state == "not started" and n in waiting:
            state = "waiting"
        states[n] = state
        note = st["error"] or (
            f"after {', '.join(after[n])}" if state in ("waiting", "not started") and after.get(n) else ""
        )
        if st["attempts"] > 1 and not st["error"]:
            note = (note + "; " if note else "") + f"{st['attempts']} attempts"
        items = f"{st['done']}/{st['total']}" if st["total"] else (str(st["done"]) if st["done"] else "-")
        hours = f"{st['hours']:.1f} h" if st["hours"] else "-"
        lines.append(f"| {n} | {state} | {items} | {hours} | {ago(st['updated'])} | {note} |")
    a = read_json(exp_runs / "analysis" / "summary.json")
    if a:
        when = ago((exp_runs / "analysis" / "summary.json").stat().st_mtime)
        lines.append(
            f"| analysis | verdict **{a.get('gate/verdict')}**, gate/pass {a.get('gate/pass')} | | | {when} | |"
        )
    legacy = sum(1 for p in exp_runs.iterdir() if p.is_dir() and p.name[:8].isdigit()) if exp_runs.exists() else 0
    lines.append("")
    if legacy:
        lines.append(f"({legacy} older timestamped folders from before ./ck are not listed.)")
    short = exp.split("-")[0]
    if live:
        lines.append(
            f"Scheduler running (pid {', '.join(str(s['pid']) for s in live)}). Follow: ./ck log {short} <condition>"
        )
    elif any(s in ("stopped", "failed") for s in states.values()):
        bad = [n for n, s in states.items() if s in ("stopped", "failed")]
        lines.append(
            f"Not finished: {', '.join(bad)}. See why: ./ck log {short} {bad[0]}. "
            f"After a fix, ./ck run {short} resumes them."
        )
    elif states and all(s == "done" for s in states.values()) and not a and cfg.get("gate"):
        lines.append(f"All done. Next: ./ck analyze {short}")
    elif a:
        lines.append(f"Next: ./ck report {short}")
    return lines


def active_experiments() -> list[str]:
    """The experiments that have run folders."""
    from .eval.gate_analysis import is_named_run

    root = runs_root()
    if not root.exists():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and (any(is_named_run(p) for p in d.iterdir()) or (d / "_scheduler").exists())
    )


def cmd_status(a) -> None:
    exps = [experiment_name(e) for e in a.experiments] or active_experiments()
    if not exps:
        print("No ./ck runs yet. Start one with: ./ck run E011")
        return
    for exp in exps:
        print("\n".join(status_lines(exp, a.tier)) + "\n")


def cmd_log(a) -> None:
    """`./ck log`: follow the log of one condition, or of the scheduler."""
    exp = experiment_name(a.experiment)
    exp_runs = runs_root() / exp
    log = exp_runs / (f"{a.condition}/run.log" if a.condition else "_scheduler.log")
    if not log.exists():
        from .eval.gate_analysis import is_named_run

        names = [p.name for p in exp_runs.iterdir() if is_named_run(p)] if exp_runs.exists() else []
        die(f"no log at {show(log)}; conditions with folders: {', '.join(names) or 'none'}")
    args = ["tail", "-n", str(a.lines)] + (["-F"] if not a.no_follow else []) + [str(log)]
    os.execvp("tail", args)


def cmd_stop(a) -> None:
    """`./ck stop`: stop the scheduler and any condition that is still running on this machine."""
    exp = experiment_name(a.experiment)
    exp_runs = runs_root() / exp
    from .eval.gate_analysis import is_named_run

    def signal_all(pids: list[int]) -> None:
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    def workers() -> list[int]:
        out = []
        for d in (p for p in exp_runs.iterdir() if is_named_run(p)) if exp_runs.exists() else []:
            h = lock_holder(d)
            if h and h.get("host") == socket.gethostname():
                out.append(int(h["pid"]))
        return out

    sched = [int(s["pid"]) for s in schedulers(exp)]
    if not sched and not workers():
        print(f"Nothing of {exp} is running on this machine.")
        return
    signal_all(sched)  # a scheduler stops its own conditions
    deadline = time.time() + 120
    while any(pid_alive(p) for p in sched) and time.time() < deadline:
        time.sleep(1)
    left = workers()  # conditions started by hand, or by a scheduler that was killed
    signal_all(left)
    while any(pid_alive(p) for p in left) and time.time() < deadline:
        time.sleep(1)
    print(f"Stopped {exp}. Finished items are kept; ./ck run {exp.split('-')[0]} resumes.")


# ----------------------------------------------------------------------------- analyze


def analyze(exp: str, cfg: dict[str, object], runs: list[str] | None = None, write: bool = True) -> dict[str, object]:
    """Compute a gate's verdict from the finished conditions and write it to runs/<experiment>/analysis."""
    from .eval.gate_analysis import ANALYZERS, find_named_runs, find_runs, load_rows

    g = cfg.get("gate") or {}
    gid = g.get("id")
    if gid not in ANALYZERS:
        die(f"{exp}: config has gate.id {gid!r}; expected one of {sorted(ANALYZERS)}")
    exp_runs = runs_root() / exp
    if runs:
        found = find_runs(exp_runs, runs)
        unfinished = [Path(r) for r in runs if Path(r) not in found.values()]
    else:
        found, unfinished = find_named_runs(exp_runs)
    for d in unfinished:
        st = run_state(Path(d))
        print(f"[analysis] not used (not finished): {show(Path(d))}: {st['state']}, {st['done']}/{st['total']} items")
    if not found:
        die(f"no finished condition runs under {show(exp_runs)}")
    rows = {k: load_rows(v) for k, v in found.items()}
    md, summary = ANALYZERS[gid](rows, g, dirs=found)
    extra_files = summary.pop("_files", {})
    note, scorer_summary = scorer_note(rows)
    md += note
    summary.update(scorer_summary)
    used = {k: show(v) for k, v in found.items()}
    md += "\n\nRuns used:\n" + "\n".join(f"- {k}: {v}" for k, v in sorted(used.items())) + "\n"
    print(md)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("gate/")}, indent=2, default=str))
    if write:
        out = exp_runs / "analysis"
        if out.exists():
            shutil.rmtree(out)
        with Run(exp, {**cfg, "analysis_of": used}, name="analysis") as run:
            (run.dir / "analysis.md").write_text(md)
            (run.dir / "runs_used.json").write_text(json.dumps(used, indent=2))
            for name, text in extra_files.items():
                (run.dir / name).write_text(text)
            run.finish(summary)
        print(f"[analysis] wrote {show(out)}")
    return summary


def scorer_note(rows: dict[str, list[dict[str, object]]]) -> tuple[str, dict[str, object]]:
    """Say which MathVerse verdicts were judged again, and which runs still hold an older scorer's verdicts."""
    from .eval.mathverse_scoring import SCORER_VERSION

    mathverse = {k: [r for r in v if r.get("dataset") == "mathverse"] for k, v in rows.items()}
    if not any(mathverse.values()):
        return "", {}
    changed = sum(r.get("correct_at_run", r["correct"]) != r["correct"] for v in mathverse.values() for r in v)
    old = sorted(k for k, v in mathverse.items() if any(r.get("scorer") != SCORER_VERSION for r in v))
    note = (
        f"\nMathVerse scorer version {SCORER_VERSION}. Verdicts that differ from the ones given at run time: {changed}."
    )
    if old:
        note += f" **Not rescored** (no saved outputs, so these keep an older scorer's verdicts): {', '.join(old)}."
    return note + "\n", {"scorer/version": SCORER_VERSION, "scorer/changed": changed, "scorer/not_rescored": old}


def cmd_analyze(a) -> None:
    cfg_path = find_config(a.experiment, a.tier)
    analyze(cfg_path.parent.name, load_config(cfg_path), a.runs, write=not a.no_write)


# ----------------------------------------------------------------------------- dryrun and check


def dryrun_order(exps: list[str], tier: str) -> list[Path]:
    """The configs to dry run, each placed after the experiments it needs."""
    order: list[Path] = []

    def add(e: str) -> None:
        p = find_config(e, tier)
        for dep in (load_config(p).get("dryrun") or {}).get("needs") or []:
            add(dep)
        if p not in order:
            order.append(p)

    for e in exps:
        add(e)
    return order


def dryrun_experiments() -> list[str]:
    return [
        d.name.split("-")[0]
        for d in sorted(EXPERIMENTS.glob("E*"))
        if (d / "config.gate.yaml").exists() and load_config(d / "config.gate.yaml").get("dryrun")
    ]


def cmd_dryrun(a) -> None:
    """Run every condition of each experiment on a tiny random Qwen3-VL (a few items, 16 tokens) in a temporary
    folder, through the same code path as the real run. Then run again, which must find everything finished.
    Uses CUDA when present, so the GPU code paths run too."""
    import torch

    from .testing.tiny_qwen3vl import build

    exps = a.experiments or dryrun_experiments()
    root = Path(a.root or Path(tempfile.gettempdir()) / "cuekeep-dryrun").resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    print(f"[dryrun] {', '.join(exps)} in {root}", flush=True)
    tiny = build(root / "tiny")
    device = (
        []
        if torch.cuda.is_available()
        else ["device=cpu", "allow_cpu=true", "model.device_map=cpu", "model.dtype=float32"]
    )
    env = {**child_env(None), "CUEKEEP_RUNS": str(root / "runs"), "CK_POLL_S": "0.5"}
    for cfg_path in dryrun_order(exps, a.tier):
        exp = cfg_path.parent.name
        dr = load_config(cfg_path).get("dryrun") or {}
        if not dr:
            print(f"[dryrun] {exp} has no dryrun block in its config; skipped")
            continue
        for cmd in dr.get("prepare") or []:
            cmd = cmd.format(tmp=root, python=sys.executable)
            print(f"[dryrun] {cmd}", flush=True)
            if subprocess.call(cmd, shell=True, cwd=REPO_ROOT, env=env) != 0:
                die(f"dry run of {exp} failed while preparing: {cmd}", 1)
        sets = [
            f"model.id={tiny}",
            "model.max_new_tokens=16",
            *device,
            *[s.format(tmp=root) for s in dr.get("set") or []],
        ]
        cmd = [
            sys.executable,
            "-m",
            "cuekeep.cli",
            "run",
            str(cfg_path),
            "--foreground",
            "--jobs",
            str(dr.get("jobs", 3)),
            "--override-gates",
            "dry run on the tiny model",
            *[x for s in sets for x in ("--set", s)],
        ]
        print(f"[dryrun] ck run {exp} ...", flush=True)
        if subprocess.call(cmd, cwd=REPO_ROOT, env=env) != 0:
            for line in status_lines_env(exp, env):
                print(line)
            die(f"dry run of {exp} FAILED. Logs: {root / 'runs' / exp}/<condition>/run.log", 1)
        again = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        n = len(load_config(cfg_path, sets).get("run_conditions") or [])
        if again.returncode != 0 or again.stdout.count("already finished") != n:
            print(again.stdout[-3000:], again.stderr[-3000:])
            die(f"dry run of {exp}: running it a second time should find all {n} conditions finished", 1)
        print(f"[dryrun] {exp}: ok ({n} conditions; a second run found them all finished)", flush=True)
    print(f"DRY RUN OK: {', '.join(exps)}")


def status_lines_env(exp: str, env: dict[str, str]) -> list[str]:
    """status_lines for the runs folder named in `env`."""
    old = os.environ.get("CUEKEEP_RUNS")
    os.environ["CUEKEEP_RUNS"] = env["CUEKEEP_RUNS"]
    try:
        return status_lines(exp)
    finally:
        if old is None:
            os.environ.pop("CUEKEEP_RUNS", None)
        else:
            os.environ["CUEKEEP_RUNS"] = old


# ----------------------------------------------------------------------------- smoke (the real model, a few items)


def smoke_problems(
    rows: list[dict[str, object]], expect: dict[str, object], conds: list[str], where: dict[str, object] | None = None
) -> list[str]:
    """What a smoke run got wrong: a condition with no row matching `smoke.where` (default: no finished row),
    or a matching row without a value `smoke.expect` requires."""
    where = where or {}
    match = [r for r in rows if all(r.get(k) == v for k, v in where.items())]
    cond_txt = f" with {', '.join(f'{k}={v!r}' for k, v in where.items())}" if where else ""
    out = [f"{c}: no finished items{cond_txt}" for c in conds if not any(r.get("condition") == c for r in match)]
    want = ", ".join(f"{k}={v!r}" for k, v in expect.items())
    for r in match:
        bad = [f"{k}={r.get(k)!r}" for k, v in expect.items() if r.get(k) != v]
        if bad:
            out.append(f"{r.get('condition')} {r.get('id')}: {', '.join(bad)} (expected {want})")
    return out


def cmd_smoke(a) -> None:
    """Run a few items of some conditions on the real model before a long run, to check what the tiny model cannot.

    The config's smoke block gives the conditions (only), the config overrides (set), the fields to print (show)
    and the values every row matching `where` must have (expect). Each condition needs at least one matching row.
    The runs go to runs/<experiment>/_smoke/, which is emptied first, never to the real condition folders. Runs of
    other experiments (source_runs) are read where they are."""
    from .tracking.config import resolve_path
    from .tracking.records import read_jsonl

    cfg_path = find_config(a.experiment, a.tier)
    cfg = load_config(cfg_path, a.set)
    exp = cfg_path.parent.name
    sm = cfg.get("smoke") or {}
    if not sm:
        die(f"{exp} has no `smoke` block in its config; nothing to check")
    short = exp.split("-")[0]
    if schedulers(exp):
        die(f"{exp} is being run by ./ck; the smoke check would share the GPU with it. ./ck stop {short} first.")
    out = runs_root() / exp / "_smoke"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    conds = list(sm.get("only") or cfg.get("run_conditions") or [])
    sets = [f"source_runs.{k}={resolve_path(v)}" for k, v in (cfg.get("source_runs") or {}).items()]
    if cfg.get("source"):  # E014/E015: one source folder
        sets.append(f"source={resolve_path(cfg['source'])}")
    sets += ["gate=null", *(sm.get("set") or []), *a.set]  # gate=null: no gate analysis of a smoke run
    cmd = [
        sys.executable,
        "-m",
        "cuekeep.cli",
        "run",
        str(cfg_path),
        "--foreground",
        "--only",
        *conds,
        "--jobs",
        str(sm.get("jobs", 1)),
        *[x for s in sets for x in ("--set", s)],
    ]
    env = {**child_env(a.gpus), "CUEKEEP_RUNS": str(out / "runs")}
    print(
        f"[smoke] {exp}: {', '.join(conds)} on the real model ({'; '.join(sm.get('set') or [])}), into {show(out)}",
        flush=True,
    )
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=REPO_ROOT, env=env)
    rows: list[dict[str, object]] = []
    for c in conds:
        f = out / "runs" / exp / c / "results.jsonl"
        if f.exists():
            rows += read_jsonl(f)[0]
    cols = ["condition", *(sm.get("show") or ["id"])]
    problems = (
        [f"ck run exited with {rc}; logs: {show(out / 'runs' / exp)}/<condition>/run.log"] if rc else []
    ) + smoke_problems(rows, sm.get("expect") or {}, conds, sm.get("where"))
    md = [
        f"Smoke check of {exp} on the real model, {datetime.now():%Y-%m-%d %H:%M}, {(time.time() - t0) / 60:.0f} min",
        f"(conditions {', '.join(conds)}; overrides {'; '.join(sm.get('set') or []) or 'none'}).",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    md += ["| " + " | ".join(str(r.get(k, "")).replace("|", "/")[:60] for k in cols) + " |" for r in rows]
    md += ["", "Result: " + ("FAILED\n- " + "\n- ".join(problems) if problems else "ok")]
    (out / "SMOKE.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md), flush=True)
    if problems:
        die(
            f"SMOKE FAILED: {exp}. Do not start the run. Send the report: ./ck report {short} "
            f"(it includes {show(out)}).",
            1,
        )
    print(f"SMOKE OK: {exp}. Next: ./ck run {short}")


def cmd_check(a) -> None:
    """`./ck check`: show the environment, run the tests and then the dry runs."""
    import torch

    git = git_state()
    print(
        f"commit {git['git_sha'][:7]}{' with local changes' if git['git_dirty'] else ''}; python "
        f"{sys.version.split()[0]}; torch {torch.__version__}; CUDA {'yes' if torch.cuda.is_available() else 'no'}"
    )
    try:
        print(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"], text=True
            ).strip()
        )
    except Exception:
        pass
    if not a.no_tests:
        print("\n[check] pytest -q", flush=True)
        if subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=REPO_ROOT, env=child_env(None)) != 0:
            die("CHECK FAILED: tests. Report the output above.", 1)
    print("\n[check] dry run", flush=True)
    a.experiments, a.root = [], None
    cmd_dryrun(a)
    print("\nCHECK OK")


# ----------------------------------------------------------------------------- report


def report_include_gz(exp: str) -> list[str]:
    """The .gz file names an experiment's gate config asks `ck report` to bring back (`report.include_gz`)."""
    cfg_path = EXPERIMENTS / exp / "config.gate.yaml"
    if not cfg_path.exists():
        return []
    return list(((load_config(cfg_path).get("report") or {}).get("include_gz")) or [])


def report_files(exps: list[str], include_all: bool) -> list[Path]:
    """The run files that go into a report. It leaves out .gz logs (except those an experiment asks for), lock files
    and, unless `include_all` is set, old folders."""
    from .eval.gate_analysis import is_named_run

    files: list[Path] = []
    for exp in exps:
        base = runs_root() / exp
        if not base.exists():
            continue
        include_gz = set(report_include_gz(exp))
        for p in sorted(base.rglob("*")):
            if (
                not p.is_file()
                or (p.suffix == ".gz" and p.name not in include_gz)
                or p.name in (".lock",)
                or p.name.endswith(".tmp")
            ):
                continue
            top = p.relative_to(base).parts[0]
            if (
                not include_all
                and (base / top).is_dir()
                and top not in ("analysis", "_scheduler", "_smoke")
                and not is_named_run(base / top)
            ):
                continue  # older timestamped folders and --fresh leftovers
            files.append(p)
    return files


def gz_sizes(exp: str) -> list[str]:
    """The size of each condition's .gz logs, which the report lists but does not include."""
    from .eval.gate_analysis import is_named_run

    base = runs_root() / exp
    out = []
    for d in sorted(p for p in base.iterdir() if is_named_run(p)) if base.exists() else []:
        mb = sum(f.stat().st_size for f in d.glob("*.gz")) / 2**20
        out.append(f"{d.name} {mb:.1f} MB")
    return out


def report_markdown(exps: list[str]) -> str:
    """The readable part of a report: commit, local changes, status, smoke result, analysis and the end of any
    failed log."""

    def sh(*cmd: str) -> str:
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
        except Exception as e:
            return f"({' '.join(cmd)} failed: {e})"

    md = [
        f"# CueKeep report, {datetime.now():%Y-%m-%d %H:%M} on {socket.gethostname()}",
        "",
        f"Commit: {sh('git', 'log', '-1', '--oneline')}",
        "",
        "Local changes (git status --short):",
        "```",
        sh("git", "status", "--short") or "(none)",
        "```",
        "",
        "git diff --stat:",
        "```",
        sh("git", "diff", "--stat") or "(none)",
        "```",
    ]
    for exp in exps:
        md += ["", f"## {exp}", ""] + status_lines(exp)
        sm = runs_root() / exp / "_smoke" / "SMOKE.md"
        if sm.exists():
            md += ["", "### Smoke check (`./ck smoke`)", "", sm.read_text().strip()]
        an = runs_root() / exp / "analysis" / "analysis.md"
        if an.exists():
            md += ["", "### Analysis", "", an.read_text().strip()]
        bad = [d for d in (runs_root() / exp).iterdir() if d.is_dir()] if (runs_root() / exp).exists() else []
        for d in sorted(bad):
            st = run_state(d)
            if st["state"] in ("failed", "stopped") and (d / "run.log").exists():
                tail = (d / "run.log").read_text(errors="replace").splitlines()[-25:]
                md += ["", f"### {d.name}: {st['state']}, last lines of run.log", "```", *tail, "```"]
        md += [
            "",
            "Per-step logs kept on the server (.gz, not in this report): " + ("; ".join(gz_sizes(exp)) or "none"),
        ]
    return "\n".join(md) + "\n"


def write_report(exps: list[str], out: Path, include_all: bool = False) -> tuple[Path, int]:
    """Pack the report, the git diff and the run files into one text archive that can be pasted."""
    md = report_markdown(exps)
    buf = io.BytesIO()
    n, size = 0, 0
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:

        def add(name: str, data: bytes) -> None:
            nonlocal n, size
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), int(time.time())
            tar.addfile(info, io.BytesIO(data))
            n, size = n + 1, size + len(data)

        add("report/REPORT.md", md.encode())
        diff = subprocess.run(["git", "diff"], cwd=REPO_ROOT, capture_output=True).stdout
        if diff:
            add("report/git.diff", diff)
        for p in report_files(exps, include_all):
            add("runs/" + str(p.relative_to(runs_root())), p.read_bytes())
    payload = base64.encodebytes(lzma.compress(buf.getvalue(), format=lzma.FORMAT_XZ)).decode()
    header = [
        "# encode_dir.sh archive",
        f"# Source: ck report {' '.join(exps)} ({socket.gethostname()}:{REPO_ROOT})",
        f"# Files: {n} | Original: {size} bytes",
        "# Extensions: all except .gz",
        "# Decode: decode_dir.sh <this file> [dest_dir]   (paths start with report/ and runs/)",
        "#",
        *[f"# {line}" for line in md.splitlines()],
        "# --- BEGIN BASE64 ---",
    ]
    out.write_text("\n".join(header) + "\n" + payload)
    print(md)
    return out, n


def cmd_report(a) -> None:
    """`./ck report`: write the report file for the named experiments, or for all that have runs."""
    exps = [experiment_name(e) for e in a.experiments] or active_experiments()
    if not exps:
        die("no experiments with ./ck runs to report")
    out = Path(a.out) if a.out else REPO_ROOT / f"report-{datetime.now():%Y%m%d-%H%M}.txt"
    out, n = write_report(exps, out, a.all)
    print(
        f"Report written: {show(out)} ({out.stat().st_size / 1024:.0f} KB, {n} files). Paste the whole file "
        f"to the laptop, with anything else you noticed."
    )


# ----------------------------------------------------------------------------- gate & new

_GATE_MARK = {"pending": "☐", "passed": "✓", "failed": "✗", "waived": "~"}
_INDEX_MARKER = "<!-- index:end -->"


def cmd_gate(a) -> None:
    """`./ck gate`: show or update the gate ledger (experiments/gates.yaml)."""
    from .tracking.gates import load_gates, set_gate

    if a.gate_cmd == "list":
        for gid, g in load_gates().items():
            print(f"{_GATE_MARK[g.get('status', 'pending')]} {gid:3s} {g.get('status', 'pending'):8s} {g['title']}")
            print(f"      experiment: {g.get('experiment') or '-'}   unlocks: {', '.join(g.get('unlocks', [])) or '-'}")
            if g.get("evidence"):
                print(
                    f"      evidence: {g['evidence']}  ({g.get('decided')}, by {g.get('decided_by')})  "
                    f"{g.get('note', '')}"
                )
        return
    try:
        g = set_gate(a.gate, a.status, a.evidence, a.note, a.by)
    except (ValueError, KeyError) as e:
        die(str(e))
    print(f"[gate] {a.gate} → {g['status']}")


def cmd_new(a) -> None:
    """`./ck new`: scaffold experiments/E###-slug/ from experiments/_template and add it to the index."""
    import re
    import shutil

    slug = re.sub(r"[^a-z0-9]+", "-", a.title.lower()).strip("-")[:48]
    ids = [int(m.group(1)) for p in EXPERIMENTS.iterdir() if (m := re.match(r"E(\d{3})-", p.name))]
    eid = f"E{max(ids, default=-1) + 1:03d}"
    folder = EXPERIMENTS / f"{eid}-{slug}"
    shutil.copytree(EXPERIMENTS / "_template", folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    today = datetime.now().date().isoformat()
    for f in folder.rglob("*"):
        if f.is_file():
            f.write_text(
                f.read_text()
                .replace("{{ID}}", eid)
                .replace("{{TITLE}}", a.title)
                .replace("{{DATE}}", today)
                .replace("{{QUESTION}}", a.question or "—")
            )
    index = EXPERIMENTS / "README.md"
    row = f"| [{eid}]({folder.name}/) | {a.title} | — | — | ☐ planned | — | {today} |\n"
    index.write_text(index.read_text().replace(_INDEX_MARKER, row + _INDEX_MARKER))
    print(
        f"created {show(folder)}. Before running: write the pre-registration, set requires_gates in "
        f"the tier configs, and add the gate to experiments/gates.yaml."
    )


# ----------------------------------------------------------------------------- argument parsing


def main(argv: list[str] | None = None) -> None:
    """Read the command line and call the command."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="ck", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def tier(p):
        p.add_argument("--tier", default="gate", help="which config.<tier>.yaml (default: gate)")

    # Run one or more experiment conditions from a configuration tier.
    p = sub.add_parser("run", help="start or resume an experiment's conditions (in the background)")
    p.add_argument("experiment", help="E011, or a path to a config file")
    p.add_argument("--only", nargs="+", metavar="CONDITION", help="run only these conditions (default: run_conditions)")
    p.add_argument(
        "--jobs", type=int, default=None, help="conditions at a time on the GPU (default: the config's jobs)"
    )
    p.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES for the jobs, e.g. 0 (default: as set)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    p.add_argument("--prefix", default="", help="folder name prefix, e.g. vd- for runs/E010/vd-full")
    p.add_argument(
        "--fresh",
        nargs="+",
        metavar="CONDITION",
        help="start these conditions over (or: all); the old folder is kept as <name>.old-<time>",
    )
    p.add_argument(
        "--override-gates", default=None, metavar="REASON", help="run although a required gate has not passed"
    )
    p.add_argument("--foreground", action="store_true", help="stay attached instead of running in the background")
    tier(p)
    p.set_defaults(func=cmd_run)

    # Show run status using paths from a configuration tier.
    p = sub.add_parser("status", help="what is done, running, stopped or failed")
    p.add_argument("experiments", nargs="*")
    tier(p)
    p.set_defaults(func=cmd_status)

    # Follow a condition log or the experiment scheduler log.
    p = sub.add_parser("log", help="follow a condition's log (or the scheduler's)")
    p.add_argument("experiment")
    p.add_argument("condition", nargs="?")
    p.add_argument("-n", "--lines", type=int, default=40)
    p.add_argument("--no-follow", action="store_true")
    p.set_defaults(func=cmd_log)

    # Stop conditions for an experiment.
    p = sub.add_parser("stop", help="stop an experiment's scheduler and conditions")
    p.add_argument("experiment")
    p.set_defaults(func=cmd_stop)

    # Analyze finished conditions and determine the gate verdict.
    p = sub.add_parser("analyze", help="compute the gate verdict from the finished conditions")
    p.add_argument("experiment")
    p.add_argument(
        "--runs", nargs="+", default=None, help="use these run folders instead (e.g. older timestamped ones)"
    )
    p.add_argument("--no-write", action="store_true", help="print only")
    tier(p)
    p.set_defaults(func=cmd_analyze)

    # Report run results and local changes.
    p = sub.add_parser("report", help="write one text file with the results, logs and local changes")
    p.add_argument("experiments", nargs="*")
    p.add_argument("--out", default=None)
    p.add_argument("--all", action="store_true", help="include older timestamped folders too")
    p.set_defaults(func=cmd_report)

    # Dry-run an experiment pipeline on a tiny model.
    p = sub.add_parser("dryrun", help="run the pipeline on a tiny random model in a temp folder")
    p.add_argument("experiments", nargs="*")
    p.add_argument("--root", default=None, help="temp folder (default: <tmp>/cuekeep-dryrun, wiped first)")
    tier(p)
    p.set_defaults(func=cmd_dryrun)

    # Run a small real-model smoke test.
    p = sub.add_parser("smoke", help="a few items on the real model before a long run (the config's smoke block)")
    p.add_argument("experiment")
    p.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES, e.g. 0 (default: as set)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    tier(p)
    p.set_defaults(func=cmd_smoke)

    # Run tests and a dry run after repository changes.
    p = sub.add_parser("check", help="tests + dry run; do this after every git pull")
    p.add_argument("--no-tests", action="store_true")
    tier(p)
    p.set_defaults(func=cmd_check)

    # Show or update the gate ledger.
    from .tracking.gates import STATUSES as GATE_STATUSES

    p = sub.add_parser("gate", help="show or update the gate ledger (experiments/gates.yaml)")
    gsub = p.add_subparsers(dest="gate_cmd", required=True)
    gsub.add_parser("list", help="list all gates and their status")
    gs = gsub.add_parser("set", help="record a gate decision")
    gs.add_argument("gate")
    gs.add_argument("status", choices=GATE_STATUSES)
    gs.add_argument("--evidence", default=None)
    gs.add_argument("--note", default="")
    gs.add_argument("--by", default="agent", choices=("agent", "human"))
    p.set_defaults(func=cmd_gate)

    # Scaffold a new experiment folder from experiments/_template.
    p = sub.add_parser("new", help="scaffold experiments/E###-slug/ and add it to the index")
    p.add_argument("title")
    p.add_argument("--question", default="", help="open question this resolves, e.g. Q1")
    p.set_defaults(func=cmd_new)

    # Internal worker for one condition in one process.
    p = sub.add_parser("worker", help="(internal) one condition in one process; ck run starts these")
    p.add_argument("config")
    p.add_argument("condition")
    p.add_argument("--prefix", default="")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--override-gates", default=None)
    p.set_defaults(func=cmd_worker)

    a = ap.parse_args(argv)
    a.argv = [x for x in argv if x != "--foreground"]
    a.func(a)


if __name__ == "__main__":
    main()
