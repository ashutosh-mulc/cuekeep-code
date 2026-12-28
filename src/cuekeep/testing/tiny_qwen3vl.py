"""Build a tiny, randomly initialised Qwen3-VL for CPU tests.

It keeps what the pipeline depends on: the model classes, tokenizer and chat template, the image processor
(32 pixels per merged token), the special tokens, positions, DeepStack and grouped key heads. Only the sizes
shrink (4 text layers, hidden size 64). The weights are random, so tests check that the code runs and that
captured tensors are consistent, not what the model says.

    python -m cuekeep.testing.tiny_qwen3vl <out_dir> [--source Qwen/Qwen3-VL-4B-Thinking]

It needs the source model's config and processor files (a few MB, no weights)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SOURCE = "Qwen/Qwen3-VL-4B-Thinking"

TEXT = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
}
VISION = {
    "depth": 2,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "out_hidden_size": 64,
    "deepstack_visual_indexes": [0],
}
MROPE_SECTION = [2, 3, 3]  # must sum to head_dim / 2


def _set_mrope(text_cfg) -> None:
    """Shrink the positional encoding sections to the tiny head size."""
    attr = "rope_parameters" if isinstance(getattr(text_cfg, "rope_parameters", None), dict) else "rope_scaling"
    rp = dict(getattr(text_cfg, attr))
    rp["mrope_section"] = list(MROPE_SECTION)
    setattr(text_cfg, attr, rp)


def build(out_dir: str | Path, source: str = SOURCE, seed: int = 0) -> Path:
    """Write a tiny random Qwen3-VL with the real processor to `out_dir`, unless it is already there."""
    import torch
    from transformers import AutoConfig, AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration

    out = Path(out_dir)
    if (out / "config.json").exists() and (out / "model.safetensors").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(source)
    for k, v in TEXT.items():
        setattr(cfg.text_config, k, v)
    for k, v in VISION.items():
        setattr(cfg.vision_config, k, v)
    _set_mrope(cfg.text_config)
    torch.manual_seed(seed)
    model = Qwen3VLForConditionalGeneration(cfg).eval()
    try:
        model.generation_config = GenerationConfig.from_pretrained(source)
    except Exception:
        pass
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(source).save_pretrained(out)
    return out


def main() -> None:
    """Build the tiny model from the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.force and Path(a.out_dir).exists():
        shutil.rmtree(a.out_dir)
    print(build(a.out_dir, a.source))


if __name__ == "__main__":
    main()
