"""MathVerse testmini (HF `AI4Math/MathVerse`, config/split `testmini`): 788 problems × 5 versions = 3,940 rows.

Columns (checked 2026-11-26 via the HF datasets-server): sample_index, problem_index (strings),
problem_version, question, image, answer, question_type (multi-choice | free-form), metadata, query_wo,
query_cot, question_for_eval.

Versions differ in how much of the problem is in the text:
  Text Dominant, Text Lite, Vision Intensive, Vision Dominant: the question and the answer choices are in
      the text; Vision Dominant moves the essential conditions (e.g. measurements) into the diagram.
  Vision Only: `question` is empty. The prompt says "According to the question shown in the image": the
      question *and its choices* are drawn in the image.
So a blank-image control on Vision Only removes the question itself, not just the visual evidence (G11).

Selection: problems, not rows. The 788 problem indices (sorted numerically) go through the repo's dev/test
split (`split_indices`); the first `limit` dev problems are used, and each arm takes the row of its version
for the same problems, so arms are paired. `ids_file` (one problem_index per line) overrides the selection,
e.g. to reuse the problem list of an earlier run. `from_disk` loads a copy saved with
`datasets.Dataset.save_to_disk` instead of the Hub (the dry run's fake MathVerse,
`cuekeep.testing.fake_mathverse`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
    key = v.strip().lower().replace(" ", "_")
    if key not in VERSIONS:
        raise ValueError(f"unknown MathVerse version {v!r}; use one of {sorted(VERSIONS)}")
    return key


def select_problems(problem_index: Sequence[str], cfg: Dict[str, Any]) -> List[str]:
    """Problem indices to use, in a fixed order (dev split prefix, or the ids file)."""
    if cfg.get("ids_file"):
        ids = [l.strip() for l in Path(cfg["ids_file"]).read_text().splitlines() if l.strip()]
        known = set(problem_index)
        missing = [i for i in ids if i not in known]
        if missing:
            raise ValueError(f"ids_file has {len(missing)} unknown problem indices, e.g. {missing[:3]}")
        return ids[: cfg.get("limit") or len(ids)]
    problems = sorted(set(problem_index), key=lambda s: (int(s) if str(s).isdigit() else float("inf"), str(s)))
    order = split_indices(len(problems), cfg.get("role", "dev"), cfg.get("dev_size", 150), cfg.get("seed", 0))
    limit = cfg.get("limit")
    return [problems[i] for i in order[: limit if limit is not None else len(order)]]


def normalize_mathverse(row: Dict[str, Any], version: str, prompt_field: str) -> Optional[Dict[str, Any]]:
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
        "meta": {"sample_index": row["sample_index"], "problem_index": row["problem_index"],
                 "version": row["problem_version"], "question_type": row.get("question_type")},
        "row_extra": {"dataset": "mathverse", "arm": ARM[version], "version": VERSIONS[version],
                      "problem_index": row["problem_index"], "question_type": row.get("question_type")},
    }


def load_mathverse(cfg: Dict[str, Any], ds=None) -> List[Dict[str, Any]]:
    """Rows of one version for the selected problems. `ds` may be passed in (tests)."""
    version = version_name(cfg.get("version", "vision_dominant"))
    if ds is None and cfg.get("from_disk"):
        from datasets import load_from_disk
        ds = load_from_disk(str(cfg["from_disk"]))
    if ds is None:
        from datasets import load_dataset
        ds = load_dataset(cfg.get("hf_id", "AI4Math/MathVerse"), cfg.get("hf_config", "testmini"),
                          split=cfg.get("split", "testmini"), revision=cfg.get("revision"))
    pv, pidx = list(ds["problem_version"]), [str(p) for p in ds["problem_index"]]
    row_of = {p: i for i, (p, v) in enumerate(zip(pidx, pv)) if v == VERSIONS[version]}
    problems = select_problems(pidx, cfg)          # from all problems, so every version picks the same ones
    rows, skipped = [], []
    for p in problems:
        if p not in row_of:
            skipped.append(p)
            continue
        r = normalize_mathverse(ds[row_of[p]], version, cfg.get("prompt_field", "query_cot"))
        (rows.append(r) if r is not None else skipped.append(p))
    if skipped:
        raise RuntimeError(f"MathVerse {VERSIONS[version]}: {len(skipped)} selected problems are unusable: {skipped[:5]}")
    return rows
