"""YAML configs with `extends:` inheritance and dotted CLI overrides.

    # experiments/E001-.../config.yaml
    extends: [configs/base.yaml, configs/model/qwen3_vl_4b_thinking.yaml]
    method: {region_size: 4}

Paths in `extends` are relative to the repo root. Later files win, and the file itself wins over
everything it extends. Overrides look like `method.region_size=2`, and values are parsed as YAML.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def runs_root() -> Path:
    """Where run folders go: `runs/` in the repo, or $CUEKEEP_RUNS (dry runs and tests use a temp folder)."""
    return Path(os.environ.get("CUEKEEP_RUNS") or REPO_ROOT / "runs").resolve()


def display_path(p: Union[str, Path]) -> Path:
    """Relative to the repo root when inside it (for messages), else as given."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT)
    except ValueError:
        return Path(p)


def resolve_path(p: Union[str, Path]) -> Path:
    """Turn a path from a config into a real path. Absolute paths stay, runs/... goes under runs_root() and
    anything else is relative to the repo."""
    q = Path(p)
    if q.is_absolute():
        return q
    if q.parts and q.parts[0] == "runs":
        return runs_root().joinpath(*q.parts[1:])
    return REPO_ROOT / q


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """`base` updated with `over`, where nested dicts are merged."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Union[str, Path], overrides: Iterable[str] = (), _seen: tuple = ()) -> Dict[str, Any]:
    """Read a config file, merge in the files it extends and apply key=value overrides."""
    path = Path(path)
    if not path.is_absolute():
        path = (REPO_ROOT / path) if not path.exists() else path.resolve()
    if path in _seen:
        raise ValueError(f"cyclic extends: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    parents: List[str] = raw.pop("extends", []) or []
    if isinstance(parents, str):
        parents = [parents]
    cfg: Dict[str, Any] = {}
    for p in parents:
        cfg = deep_merge(cfg, load_config(REPO_ROOT / p, (), _seen + (path,)))
    cfg = deep_merge(cfg, raw)
    for ov in overrides:
        key, _, val = ov.partition("=")
        if not _:
            raise ValueError(f"override must be key=value: {ov}")
        node = cfg
        *parts, last = key.split(".")
        for part in parts:
            node = node.setdefault(part, {})
        node[last] = yaml.safe_load(val)
    return cfg
