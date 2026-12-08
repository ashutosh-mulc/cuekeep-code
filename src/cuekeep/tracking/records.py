"""Per-item record files that survive a crash and can be resumed.

A run killed mid-write can leave a half-written last line in results.jsonl, or a half-written gzip member
at the end of a .jsonl.gz file. The readers here stop at the first broken record and say so; `repair`
rewrites a file to the complete records of the items that finished.

Writing order per item (conditions/runner.py): the .gz records first, then the results.jsonl row. The
row is the commit point: an item counts as done only once its row is in results.jsonl.
"""
from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

Record = Dict[str, Any]


def read_jsonl(path: Path) -> Tuple[List[Record], bool]:
    """(records, clean). Stops at the first line that is not complete JSON; clean is False if it had to."""
    path = Path(path)
    if not path.exists():
        return [], True
    out: List[Record] = []
    text = path.read_text()
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            return out, False
        if i == len(lines) - 1:                      # last line without its newline: written, but not finished
            return out, False
    return out, True


def read_jsonl_gz(path: Path) -> Tuple[List[Record], bool]:
    """(records, clean) for a gzip file of JSON lines, possibly several gzip members, possibly cut short."""
    path = Path(path)
    if not path.exists():
        return [], True
    out: List[Record] = []
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                if not line.endswith("\n"):
                    return out, False
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    return out, False
    except (EOFError, OSError, zlib.error):
        return out, False
    return out, True


def append_jsonl(path: Path, record: Record) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
        fh.flush()


def append_jsonl_gz(path: Path, record: Record) -> None:
    """One gzip member per record, closed at once, so a crash can only cut the record being written."""
    with gzip.open(path, "at") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def repair(path: Path, keep_ids: Iterable[str]) -> int:
    """Rewrite `path` (.jsonl or .jsonl.gz) to its complete records whose `id` is in keep_ids, first copy of
    each. Returns the number of records dropped; does nothing (and returns 0) if nothing needs dropping."""
    path = Path(path)
    gz = path.suffix == ".gz"
    records, clean = (read_jsonl_gz if gz else read_jsonl)(path)
    keep = set(keep_ids)
    seen, kept = set(), []
    for r in records:
        if r.get("id") in keep and r.get("id") not in seen:
            seen.add(r["id"])
            kept.append(r)
    dropped = len(records) - len(kept)
    if clean and dropped == 0:
        return 0
    tmp = path.with_name(path.name + ".tmp")
    opener = (lambda p: gzip.open(p, "wt")) if gz else (lambda p: open(p, "w"))
    with opener(tmp) as fh:
        for r in kept:
            fh.write(json.dumps(r, default=str) + "\n")
    tmp.replace(path)
    return dropped + (0 if clean else 1)
