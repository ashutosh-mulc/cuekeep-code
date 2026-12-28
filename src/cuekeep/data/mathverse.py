"""MathVerse testmini (Hugging Face AI4Math/MathVerse): 788 problems in 5 versions, 3,940 rows.

The versions differ in how much of the problem is written as text:
    Text Dominant, Text Lite, Vision Intensive, Vision Dominant   the question and choices are text. Vision
        Dominant moves the essential facts, such as measurements, into the diagram.
    Vision Only   the question text is empty. The question and its choices are drawn in the image, so a blank
        image removes the question itself (G11).

Selection is by problem. The problem numbers are sorted and split into dev and test (split_indices), and the
first `limit` of the chosen part are used. Each version takes the same problems, so versions are paired.
ids_file (one problem number per line) replaces the selection. from_disk reads a saved copy instead of the
Hub (used by the dry run's fake MathVerse)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import split_indices

VERSIONS = {
    "text_dominant": "Text Dominant",
    "text_lite": "Text Lite",
    "vision_intensive": "Vision Intensive",
    "vision_dominant": "Vision Dominant",
    "vision_only": "Vision Only",
}
ARM = {"text_dominant": "td", "text_lite": "tl", "vision_intensive": "vi", "vision_dominant": "vd", "vision_only": "vo"}


def version_name(v: str) -> str:
    """The canonical key of a version name such as "Vision Dominant". Raises for unknown names."""
    key = v.strip().lower().replace(" ", "_")
    if key not in VERSIONS:
        raise ValueError(f"unknown MathVerse version {v!r}; use one of {sorted(VERSIONS)}")
    return key


def select_problems(problem_index: Sequence[str], cfg: dict[str, Any]) -> list[str]:
    """Problem indices to use, in a fixed order (dev split prefix, or the ids file). `offset` skips that many problems
    first, so that a later experiment can take problems no earlier one used."""
    if cfg.get("ids_file"):
        ids = [l.strip() for l in Path(cfg["ids_file"]).read_text().splitlines() if l.strip()]
        known = set(problem_index)
        missing = [i for i in ids if i not in known]
        if missing:
            raise ValueError(f"ids_file has {len(missing)} unknown problem indices, e.g. {missing[:3]}")
        return ids[: cfg.get("limit") or len(ids)]
    problems = sorted(set(problem_index), key=lambda s: (int(s) if str(s).isdigit() else float("inf"), str(s)))
    order = split_indices(len(problems), cfg.get("role", "dev"), cfg.get("dev_size", 150), cfg.get("seed", 0))
    limit, offset = cfg.get("limit"), int(cfg.get("offset") or 0)
    picked = order[offset:] if limit is None else order[offset : offset + int(limit)]
    if offset and limit is not None and len(picked) < int(limit):
        raise ValueError(f"asked for {limit} problems from {offset} on, but the split has only {len(order)}")
    return [problems[i] for i in picked]


def normalize_mathverse(row: dict[str, Any], version: str, prompt_field: str) -> dict[str, Any] | None:
    """One dataset row as a run item, or None if it has no image or no question."""
    image = row.get("image")
    question = row.get(prompt_field) or ""
    if image is None or not question:
        return None
    return {
        "id": f"mathverse-{row['sample_index']}",
        "image": image.convert("RGB"),
        "question": question,
        "system": None,
        "answer": row.get("answer"),
        "bbox": None,
        "meta": {
            "sample_index": row["sample_index"],
            "problem_index": row["problem_index"],
            "version": row["problem_version"],
            "question_type": row.get("question_type"),
        },
        "row_extra": {
            "dataset": "mathverse",
            "arm": ARM[version],
            "version": VERSIONS[version],
            "problem_index": row["problem_index"],
            "question_type": row.get("question_type"),
        },
    }


def load_mathverse(cfg: dict[str, Any], ds=None) -> list[dict[str, Any]]:
    """Rows of one version for the selected problems. `ds` may be passed in (tests)."""
    version = version_name(cfg.get("version", "vision_dominant"))
    if ds is None and cfg.get("from_disk"):
        from datasets import load_from_disk

        ds = load_from_disk(str(cfg["from_disk"]))
    if ds is None:
        from datasets import load_dataset

        ds = load_dataset(
            cfg.get("hf_id", "AI4Math/MathVerse"),
            cfg.get("hf_config", "testmini"),
            split=cfg.get("split", "testmini"),
            revision=cfg.get("revision"),
        )
    pv, pidx = list(ds["problem_version"]), [str(p) for p in ds["problem_index"]]
    row_of = {p: i for i, (p, v) in enumerate(zip(pidx, pv)) if v == VERSIONS[version]}
    problems = select_problems(pidx, cfg)  # from all problems, so every version picks the same ones
    rows, skipped = [], []
    for p in problems:
        if p not in row_of:
            skipped.append(p)
            continue
        r = normalize_mathverse(ds[row_of[p]], version, cfg.get("prompt_field", "query_cot"))
        (rows.append(r) if r is not None else skipped.append(p))
    if skipped:
        raise RuntimeError(
            f"MathVerse {VERSIONS[version]}: {len(skipped)} selected problems are unusable: {skipped[:5]}"
        )
    return rows
