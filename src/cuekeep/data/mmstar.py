"""MMStar (`Lin-Chen/MMStar`, split val): 1,500 multiple choice questions, all with the choices in the question text.

Used by E028. The items are a fixed seeded sample, so every model and condition sees the same ones in the same
order. The instruction to reason first has the wording of MathVerse's `query_cot`, so the two benchmarks of E028
ask for reasoning in the same way. from_disk reads a saved copy (used by the dry run)."""

from __future__ import annotations

from typing import Any

from .wherewhat import _open, sample_indices

PROMPT = (
    "Please first conduct reasoning, and then answer the question and provide the correct option letter, "
    "e.g., A, B, C, D, at the end.\nQuestion: {question}"
)
DEFAULTS = {"hf_id": "Lin-Chen/MMStar", "split": "val", "data_files": "mmstar.parquet", "prompt": PROMPT}


def _to_rgb(img: Any):
    """Accept a PIL image, raw image bytes, or an HF `{'bytes': ...}` dict and return an RGB PIL image."""
    if isinstance(img, dict) and "bytes" in img:
        img = img["bytes"]
    if isinstance(img, (bytes, bytearray)):
        from io import BytesIO

        from PIL import Image

        img = Image.open(BytesIO(img))
    return img.convert("RGB")


def normalize_mmstar(row: dict[str, Any], prompt: str) -> dict[str, Any]:
    """One dataset row as a run item. Raises on a gold answer that is not one of the letters A to D."""
    gold = str(row["answer"]).strip().upper()
    if gold not in ("A", "B", "C", "D"):
        raise ValueError(f"mmstar-{row['index']}: gold answer {row['answer']!r} is not A, B, C or D")
    return {
        "id": f"mmstar-{row['index']}",
        "image": _to_rgb(row["image"]),
        "question": prompt.format(question=str(row["question"]).strip()),
        "system": None,
        "answer": gold,
        "bbox": None,
        "meta": {"question_type": "multi-choice"},
        "row_extra": {
            "dataset": "mmstar",
            "question_type": "multi-choice",
            "category": row.get("category"),
            "l2_category": row.get("l2_category"),
        },
    }


def load_mmstar(cfg: dict[str, Any], ds: Any | None = None) -> list[dict[str, Any]]:
    """The seeded sample of `cfg["n"]` items. `ds` may be passed in (tests)."""
    cfg = {**DEFAULTS, **{k: v for k, v in cfg.items() if v is not None}}
    ds = _open(cfg) if ds is None else ds
    items = [normalize_mmstar(ds[i], cfg["prompt"]) for i in sample_indices(len(ds), int(cfg["n"]), cfg.get("seed", 0))]
    if len({it["id"] for it in items}) != len(items):
        raise ValueError("MMStar: the sample holds the same id twice")
    return items
