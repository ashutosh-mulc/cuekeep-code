"""Named visual-token conditions for free-running generation (gates G11–G13, research/decisions/0008).

full, fastv, dstp, blank_image, blank_image_mean, region_mask. All write the same per-example schema
(see runner.py). Masking hooks are in masking.py; box → token mapping and blank images in regions.py.
"""
from .masking import DSTP, FastV, MaskPolicy, RegionMask, StepProbe, VisualKeyMasking, head_softmax
from .regions import bbox_to_cells, blank_like, random_rect_like, rect_positions

__all__ = ["DSTP", "FastV", "MaskPolicy", "RegionMask", "StepProbe", "VisualKeyMasking", "head_softmax",
           "bbox_to_cells", "blank_like", "random_rect_like", "rect_positions"]
