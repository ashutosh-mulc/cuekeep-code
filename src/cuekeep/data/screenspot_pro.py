"""ScreenSpot-Pro, clicking on high resolution screenshots.

Two sources:
    source_annotations: local   the original release (Hugging Face likaixin/ScreenSpot-Pro), used on the
        server since 2026-11-15. annotations_dir holds 26 JSON files, one per application. The image of an
        entry is images_dir/img_filename and bbox is [x1, y1, x2, y2] in pixels. Entries are joined in file
        name order, which reproduces the item numbers of E000.
    otherwise   datasets.load_dataset(hf_id) with explicit question_field, bbox_field, bbox_format (xyxy or
        xywh) and bbox_units (pixels or relative). A list box without a format is an error, because the two
        formats cannot be told apart.

Prompts (config key prompt):
    bare        the instruction alone. The model then explains how to do it instead of clicking.
    gui_click   the default from 2026-11-15, VLMEvalKit's prompt asking for pyautogui.click(x=?, y=?).
        Qwen3-VL answers with coordinates from 0 to 1000, and score_click records hits under that reading and
        under absolute pixels.

Boxes are returned as (x, y, w, h) in the units of bbox_units."""

from __future__ import annotations

import glob
import json
import os
import re
from collections.abc import Sequence
from typing import Any

from . import take_usable

_QUESTION_KEYS = ("instruction", "question", "prompt", "query", "caption")
_ANSWER_KEYS = ("answer", "response", "label", "target_description", "description")
_BBOX_KEYS = ("bbox", "target_bbox", "bbox_xywh", "bounding_box", "box", "target_box", "coordinates")

BBox = tuple[float, float, float, float]  # x, y, w, h

GUI_SYSTEM = (
    "You are a GUI agent. You are given a task and a screenshot of the screen. "
    "The answer format is `pyautogui.click(x=?, y=?), x and y is necessary`"
)
GUI_USER = "Please complete the following tasks by clicking using `pyautogui.click`:\n{instruction}"
_CLICK = re.compile(r"x\s*=\s*([\d.]+)\s*,\s*y\s*=\s*([\d.]+)")


def build_prompt(instruction: str, style: str = "gui_click") -> tuple[str | None, str]:
    """(system, user) prompt for one instruction."""
    if style == "bare":
        return None, instruction
    if style == "gui_click":
        return GUI_SYSTEM, GUI_USER.format(instruction=instruction)
    raise ValueError(f"unknown ScreenSpot-Pro prompt style {style!r} (bare | gui_click)")


def score_click(text: str, bbox_xywh: BBox, img_size: tuple[int, int]) -> dict[str, Any]:
    """Read the last x=, y= after </think> and test it against the pixel box, under both Qwen3-VL's 0 to 1000 scale
    (hit_rel1000) and absolute pixels (hit_pixels). Edges count as inside."""
    answer = text.split("</think>")[-1]
    found = _CLICK.findall(answer) or _CLICK.findall(text)
    out: dict[str, Any] = {"parsed": bool(found), "point": None, "hit_rel1000": False, "hit_pixels": False}
    if not found:
        return out
    x, y = (float(v) for v in found[-1])
    bx, by, bw, bh = bbox_xywh
    w, h = img_size

    def inside(px: float, py: float) -> bool:
        return bx <= px <= bx + bw and by <= py <= by + bh

    out.update(point=(x, y), hit_rel1000=inside(x / 1000 * w, y / 1000 * h), hit_pixels=inside(x, y))
    return out


def _text(sample: dict[str, Any], keys: Sequence[str]) -> str | None:
    for k in keys:
        v = sample.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def parse_bbox(value: Any, bbox_format: str | None) -> BBox | None:
    """A box as (x, y, w, h). Dictionary boxes name their fields, list boxes need bbox_format."""
    if isinstance(value, dict):
        x = value.get("x", value.get("x1", value.get("left")))
        y = value.get("y", value.get("y1", value.get("top")))
        w = value.get("w", value.get("width"))
        h = value.get("h", value.get("height"))
        if w is None and x is not None and value.get("x2") is not None:
            w = float(value["x2"]) - float(x)
        if h is None and y is not None and value.get("y2") is not None:
            h = float(value["y2"]) - float(y)
        if None not in (x, y, w, h):
            return float(x), float(y), float(w), float(h)
        return None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            a, b, c, d = (float(v) for v in value)
        except (TypeError, ValueError):
            return None
        if bbox_format == "xywh":
            return a, b, c, d
        if bbox_format == "xyxy":
            if c < a or d < b:
                raise ValueError(f"bbox {value} is not x1,y1,x2,y2 (x2<x1 or y2<y1); check bbox_format")
            return a, b, c - a, d - b
        raise ValueError(f"list bbox {value} is ambiguous; set bbox_format: xyxy | xywh in the dataset config")
    return None


class LocalScreenSpotPro:
    """The original release on disk, indexable like a dataset: ds[i] reads one image."""

    def __init__(self, annotations_dir: str, images_dir: str):
        files = sorted(glob.glob(os.path.join(annotations_dir, "*.json")))
        if not files:
            raise FileNotFoundError(f"no *.json annotation files in {annotations_dir}")
        self.entries: list[dict[str, Any]] = [e for f in files for e in json.load(open(f))]
        self.images_dir = images_dir

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int) -> dict[str, Any]:
        """The annotation of entry `i` with its image opened."""
        from PIL import Image

        e = dict(self.entries[i])
        path = os.path.join(self.images_dir, e["img_filename"])
        if not os.path.exists(path):
            raise FileNotFoundError(f"image for entry {i} ({e.get('id')}) not found: {path}")
        e["image"] = Image.open(path)
        return e


def make_normalizer(cfg: dict[str, Any]):
    """A function that turns one raw row into a sample, using the configured field names."""
    fmt = cfg.get("bbox_format")
    bbox_keys = [cfg["bbox_field"]] if cfg.get("bbox_field") else list(_BBOX_KEYS)
    q_keys = [cfg["question_field"]] if cfg.get("question_field") else list(_QUESTION_KEYS)
    style = cfg.get("prompt", "bare")

    def normalize(s: dict[str, Any], i: int) -> dict[str, Any] | None:
        """One row as a sample, or None when the image, instruction or box is missing."""
        image = s.get("image") or s.get("screenshot")
        instruction = _text(s, q_keys)
        bb = next((b for b in (parse_bbox(s.get(k), fmt) for k in bbox_keys) if b is not None), None)
        if image is None or instruction is None or bb is None:
            return None
        system, question = build_prompt(instruction, style)
        image = image.convert("RGB")
        return {
            "id": f"sspro-{i}",
            "image": image,
            "question": question,
            "system": system,
            "answer": _text(s, _ANSWER_KEYS),
            "bbox": bb,
            "meta": {
                "index": i,
                "instruction": instruction,
                "bbox_units": cfg.get("bbox_units"),
                "img_size": tuple(s.get("img_size") or image.size),
                "prompt": style,
                **{k: s[k] for k in ("id", "application", "platform", "group", "ui_type") if k in s},
            },
        }

    return normalize


def load_screenspot_pro(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """The ScreenSpot-Pro samples, from local annotation files or from the hub."""
    if cfg.get("source_annotations") == "local":
        ds = LocalScreenSpotPro(cfg["annotations_dir"], cfg["images_dir"])
        cfg = {
            "question_field": "instruction",
            "bbox_field": "bbox",
            "bbox_format": "xyxy",
            "bbox_units": "pixels",
            **cfg,
        }
    else:
        from datasets import load_dataset

        ds = load_dataset(cfg.get("hf_id", "Voxel51/ScreenSpot-Pro"), split=cfg.get("split", "train"))
    rows, skipped = take_usable(
        ds,
        cfg.get("seed", 0),
        cfg.get("limit"),
        make_normalizer(cfg),
        role=cfg.get("role", "all"),
        dev_size=cfg.get("dev_size", 0),
    )
    if not rows:
        raise RuntimeError(
            f"ScreenSpot-Pro yielded no usable samples (skipped {skipped}). Columns present: "
            f"{getattr(ds, 'column_names', '?')}. Set question_field / bbox_field / bbox_format in the config, "
            f"or use source_annotations: local with annotations_dir and images_dir."
        )
    return rows
