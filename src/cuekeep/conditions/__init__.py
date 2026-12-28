"""The named visual token conditions for free running generation (gates G11 to G13, decisions/0008).

The conditions are full, fastv, dstp, blank_image, blank_image_mean, region_mask and a few more in runner.py,
which also defines the files every condition writes. masking.py hides tokens during generation.
regions.py maps a pixel box to tokens and makes the blank images."""

from .masking import (
    DSTP,
    FastV,
    ImageOff,
    MaskPolicy,
    RegionMask,
    StepProbe,
    VisionPulse,
    VisualKeyMasking,
    head_logits,
    head_softmax,
)
from .regions import bbox_to_cells, blank_like, random_rect_like, rect_positions

__all__ = [
    "DSTP",
    "FastV",
    "ImageOff",
    "MaskPolicy",
    "RegionMask",
    "StepProbe",
    "VisionPulse",
    "VisualKeyMasking",
    "bbox_to_cells",
    "blank_like",
    "head_logits",
    "head_softmax",
    "random_rect_like",
    "rect_positions",
]
