"""Run folders: one folder per run with everything needed to trace a number back to its source.

Two kinds of folder:
    named    runs/<experiment>/<name>/, used by ./ck run. The first attempt creates it and a later run of
             the same thing reopens it and continues. Each attempt is listed in meta.json. Reopening with a
             different config raises RunConfigChanged, because mixing two configs would break comparisons.
    stamped  runs/<experiment>/<date>-<time>[-tag]/, used by scripts/run.py. A new folder each time.

Files:
    config.yaml    the resolved config
    meta.json      status and, per attempt, the git commit, local changes, command, host, start, end, error
    env.json       Python, torch, transformers, CUDA and GPU versions
    metrics.jsonl  one JSON object per log() call
    summary.json   final numbers, written when the run finishes
    run.log        everything the run printed, all attempts
    .lock          host and process using the folder, removed when it exits

The status in meta.json is running, ok, failed or stopped (interrupted or killed)."""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import yaml

from .config import REPO_ROOT, runs_root

# Keys that may differ between attempts of one named run: the gate-override reason is recorded, not compared.
VOLATILE_KEYS = ("gate_override",)


class RunConfigChanged(RuntimeError):
    """A named run was reopened with a different config."""


class RunLocked(RuntimeError):
    """Another live process is using this run folder."""


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def git_state() -> dict[str, Any]:
    sha = _git("rev-parse", "HEAD")
    return {"git_sha": sha, "git_dirty": bool(_git("status", "--porcelain")) if sha != "unknown" else None}


def env_snapshot() -> dict[str, Any]:
    """The Python, package and GPU versions of this machine, saved with every run."""
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    for mod in ("torch", "transformers", "accelerate", "flash_attn", "vlmeval", "lmms_eval"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import torch

        env["cuda_available"] = torch.cuda.is_available()
        env["torch_cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        env["gpus"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "mem_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1),
            }
            for i in range(torch.cuda.device_count())
        ]
    except Exception:
        pass
    try:
        env["nvidia_smi"] = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total,memory.used",
                    "--format=csv,noheader",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()
        )
    except Exception:
        env["nvidia_smi"] = None
    return env


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(cfg: dict[str, Any]) -> str:
    """cfg['device'], or cpu when CUDA is missing and the config allows CPU. Exits with a message otherwise."""
    want = cfg.get("device", "cuda")
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if want.startswith("cuda") and not has_cuda:
        if cfg.get("allow_cpu"):
            print("[run] CUDA not available; this experiment allows CPU, continuing on cpu.")
            return "cpu"
        sys.exit(
            "[run] CUDA not available. Run this on the GPU server, or set allow_cpu: true for CPU-only experiments."
        )
    return want


def pid_alive(pid: int | None) -> bool:
    """Whether a process with this id exists."""
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _normal(cfg: dict[str, Any]) -> dict[str, Any]:
    """The config as YAML would store it, without the volatile keys, so that two configs compare equal."""
    return yaml.safe_load(yaml.safe_dump({k: v for k, v in cfg.items() if k not in VOLATILE_KEYS}, sort_keys=True))


def config_diff(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ, as 'key: old -> new'."""
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[str] = []
        for k in sorted(set(old) | set(new), key=str):
            out += config_diff(old.get(k, "<unset>"), new.get(k, "<unset>"), f"{prefix}{k}.")
        return out
    return [] if old == new else [f"{prefix[:-1]}: {old!r} -> {new!r}"]


def lock_holder(run_dir: Path) -> dict[str, Any] | None:
    """Who holds the folder's lock, if that process is (or may be) alive. A dead holder on this host is ignored."""
    lock = read_json(Path(run_dir) / ".lock")
    if not lock:
        return None
    if lock.get("host") == socket.gethostname() and not pid_alive(lock.get("pid")):
        return None
    return lock


class Run:
    """One run folder. It records the config, environment, attempts and metrics, and a named folder is locked while
    it runs."""

    def __init__(
        self,
        exp_id: str,
        cfg: dict[str, Any],
        tag: str | None = None,
        root: Path | None = None,
        name: str | None = None,
    ):
        """With `name`, open or resume the fixed folder <exp_id>/<name>. Without it, make a new folder named by the
        time. A changed config or a live lock raises an error."""
        base = Path(root) if root else runs_root()
        self.cfg = cfg
        self.name = name
        self._t0 = time.time()
        self._closed = False
        if name is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.dir = base / exp_id / (f"{stamp}-{tag}" if tag else stamp)
            self.dir.mkdir(parents=True, exist_ok=False)
            previous = None
        else:
            self.dir = base / exp_id / name
            self.dir.mkdir(parents=True, exist_ok=True)
            previous = read_json(self.dir / "meta.json")
        if previous is not None:
            stored = yaml.safe_load((self.dir / "config.yaml").read_text()) or {}
            diff = config_diff(_normal(stored), _normal(cfg))
            if diff:
                raise RunConfigChanged(
                    f"{self.dir} was started with a different config:\n  "
                    + "\n  ".join(diff[:20])
                    + "\nRun it with the original settings to resume, or start it over with --fresh "
                    "(the old folder is kept as <name>.old-<time>)."
                )
        holder = lock_holder(self.dir) if name is not None else None
        if holder:
            raise RunLocked(
                f"{self.dir} is in use by pid {holder.get('pid')} on {holder.get('host')} "
                f"(since {holder.get('since')}). Wait for it, or stop it first. "
                f"If that process is gone, delete {self.dir / '.lock'}."
            )
        if previous is None:
            (self.dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if name is not None:
            (self.dir / ".lock").write_text(
                json.dumps(
                    {
                        "host": socket.gethostname(),
                        "pid": os.getpid(),
                        "since": datetime.now().isoformat(timespec="seconds"),
                    }
                )
            )
        now = datetime.now().isoformat(timespec="seconds")
        git = git_state()
        attempt = {
            "n": 1,
            "started": now,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "argv": sys.argv,
            **git,
            "status": "running",
        }
        if previous is None:
            self.meta: dict[str, Any] = {"exp_id": exp_id, "name": name, "tag": tag, "started": now, "attempts": []}
        else:
            self.meta = previous
            self.meta.setdefault("attempts", [])
            attempt["n"] = len(self.meta["attempts"]) + 1
        self.meta["attempts"].append(attempt)
        self.meta.update(git, argv=sys.argv, status="running")
        self.meta.pop("error", None)
        self._write_meta()
        (self.dir / "env.json").write_text(json.dumps(env_snapshot(), indent=2))
        self._metrics = open(self.dir / "metrics.jsonl", "a")
        self._wandb = None
        if cfg.get("tracking", {}).get("wandb"):
            try:
                import wandb

                self._wandb = wandb.init(
                    project=cfg["tracking"].get("wandb_project", "cuekeep"),
                    name=f"{exp_id}/{self.dir.name}",
                    config=cfg,
                    dir=str(self.dir),
                )
            except Exception as e:  # never fail a run because of the logger
                print(f"[tracking] wandb disabled: {e}")
        if git["git_dirty"]:
            print("[tracking] note: the checkout has local changes; meta.json records git_dirty.")
        if attempt["n"] > 1:
            print(f"[tracking] resuming {self.dir} (attempt {attempt['n']})")

    # ---- state
    @property
    def attempt(self) -> int:
        return self.meta["attempts"][-1]["n"]

    def update_attempt(self, **fields: Any) -> None:
        """Add fields to the current attempt in meta.json (e.g. loaded=<time> once the model is in memory)."""
        self.meta["attempts"][-1].update(fields)
        self._write_meta()

    def _write_meta(self) -> None:
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2, default=str))
        tmp.replace(self.dir / "meta.json")

    def log(self, **metrics: Any) -> None:
        metrics.setdefault("t", round(time.time() - self._t0, 3))
        metrics.setdefault("attempt", self.attempt)
        self._metrics.write(json.dumps(metrics, default=float) + "\n")
        self._metrics.flush()
        if self._wandb:
            self._wandb.log(metrics)

    def _close(self, status: str, error: str | None = None) -> None:
        """Record how the attempt ended and release the lock."""
        if self._closed:
            return
        self._closed = True
        now = datetime.now().isoformat(timespec="seconds")
        att = self.meta["attempts"][-1]
        att.update(status=status, ended=now, seconds=round(time.time() - self._t0, 1))
        if error:
            att["error"] = error
            self.meta["error"] = error
        self.meta.update(
            status=status, ended=now, seconds=round(sum(a.get("seconds") or 0 for a in self.meta["attempts"]), 1)
        )
        self._write_meta()
        self._metrics.close()
        if self._wandb:
            self._wandb.finish()
        lock = self.dir / ".lock"
        if self.name is not None and (read_json(lock) or {}).get("pid") == os.getpid():
            lock.unlink(missing_ok=True)

    def finish(self, summary: dict[str, Any], status: str = "ok") -> None:
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        if self._wandb:
            self._wandb.summary.update(summary)
        self._close(status)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Mark the run stopped or failed when the block ends without a call to finish()."""
        if exc_type is None:
            self._close("stopped", "the runner returned without calling finish()") if not self._closed else None
            return
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            self._close("stopped", f"interrupted ({exc_type.__name__})")
        else:
            tail = "".join(traceback.format_exception(exc_type, exc, tb)[-3:]).strip()
            self._close("failed", f"{exc_type.__name__}: {exc}\n{tail}")
