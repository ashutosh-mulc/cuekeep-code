"""Image regions → visual-token positions, and the image transforms of the blank-image conditions.

Qwen3-VL resizes an image to a multiple of 32 px (16 px patches, 2×2 spatial merge) and emits one token per
merged cell, row-major (E000 checked `token_order_row_major` on the server). Merged cell (i, j) of a gh × gw
grid therefore covers original pixels x ∈ [j·W/gw, (j+1)·W/gw), y ∈ [i·H/gh, (i+1)·H/gh) up to the
resize rounding. A box maps to every cell it overlaps (no margin).
"""
from __future__ import annotations

import math
import random
import zlib
from typing import List, Optional, Sequence, Tuple

Rect = Tuple[int, int, int, int]          # rows [r0, r1), cols [c0, c1) on the merged grid


def bbox_to_cells(bbox_xyxy: Sequence[float], img_size: Tuple[int, int], grid_h: int, grid_w: int) -> Rect:
    """Cells of a gh × gw grid that a pixel box [x0, y0, x1, y1] (image of size (W, H)) overlaps."""
    W, H = img_size
    x0, y0, x1, y1 = (float(v) for v in bbox_xyxy)
    if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
        raise ValueError(f"box {bbox_xyxy} must be non-empty and inside the {W}x{H} image")
    c0 = int(math.floor(x0 * grid_w / W))
    c1 = int(math.ceil(x1 * grid_w / W))
    r0 = int(math.floor(y0 * grid_h / H))
    r1 = int(math.ceil(y1 * grid_h / H))
    return max(r0, 0), min(r1, grid_h), max(c0, 0), min(c1, grid_w)


def rect_positions(rect: Rect, span_start: int, grid_w: int) -> List[int]:
    """Absolute token positions of a rectangle of merged cells (row-major within the image span)."""
    r0, r1, c0, c1 = rect
    return [span_start + i * grid_w + j for i in range(r0, r1) for j in range(c0, c1)]


def _overlap(a: Rect, b: Rect) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def random_rect_like(rect: Rect, grid_h: int, grid_w: int, seed_key: str) -> Tuple[Rect, bool]:
    """A rectangle with the same shape as `rect`, placed uniformly at random among the placements that
    do not overlap it. Seeded by `seed_key` (e.g. the item id), so reruns pick the same one.

    Returns (rect, overlaps). `overlaps` is True only when no disjoint placement exists; the placement
    with the least overlap is then returned, and the caller records it.
    """
    h, w = rect[1] - rect[0], rect[3] - rect[2]
    places = [(r, r + h, c, c + w) for r in range(grid_h - h + 1) for c in range(grid_w - w + 1)]
    rng = random.Random(zlib.crc32(seed_key.encode()))
    free = [p for p in places if not _overlap(p, rect)]
    if free:
        return rng.choice(free), False

    def inter(p: Rect) -> int:
        return max(0, min(p[1], rect[1]) - max(p[0], rect[0])) * max(0, min(p[3], rect[3]) - max(p[2], rect[2]))
    best = min(inter(p) for p in places if p != rect) if len(places) > 1 else None
    cands = [p for p in places if p != rect and inter(p) == best] or [rect]
    return rng.choice(cands), True


def blank_like(image, fill: str = "gray"):
    """An image of the same size and mode as `image`, filled with one colour.

    gray  (128, 128, 128): the main no-image control.
    mean  the image's own mean RGB colour.
    Same size means the same resize, the same number of visual tokens and the same prompt layout.
    """
    from PIL import Image, ImageStat

    img = image.convert("RGB")
    if fill == "gray":
        colour: Tuple[int, int, int] = (128, 128, 128)
    elif fill == "mean":
        colour = tuple(int(round(c)) for c in ImageStat.Stat(img).mean[:3])   # type: ignore[assignment]
    else:
        raise ValueError(f"fill must be gray or mean, got {fill!r}")
    return Image.new("RGB", img.size, colour)


def describe_rect(rect: Optional[Rect]) -> Optional[List[int]]:
    return None if rect is None else [int(v) for v in rect]
