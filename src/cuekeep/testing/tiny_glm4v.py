"""Build a tiny, randomly initialised GLM-4.1V for CPU tests, the second model family next to tiny_qwen3vl.

It keeps the model classes, tokenizer and chat template, image processor, special tokens, 3D positions and
grouped key heads, and shrinks only the sizes. The weights are random.

    python -m cuekeep.testing.tiny_glm4v <out_dir> [--source zai-org/GLM-4.1V-9B-Thinking]

It needs the source model's config and processor files (a few MB, no weights)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SOURCE = "zai-org/GLM-4.1V-9B-Thinking"
REVISION = "3c1471e51dc811b589d4d12b1c1c7c1c941267c2"

# head_dim is 128 / 4 = 32 and half of it is rotated (partial_rotary_factor 0.5), so the sections sum to 8.
TEXT = {
    "hidden_size": 128,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}
VISION = {"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 128}
MROPE_SECTION = [2, 3, 3]


def build(out_dir: str | Path, source: str = SOURCE, seed: int = 0) -> Path:
    """Write a tiny random GLM-4.1V with the real processor to `out_dir`, unless it is already there."""
    import torch
    from transformers import AutoConfig, AutoProcessor, GenerationConfig, Glm4vForConditionalGeneration

    out = Path(out_dir)
    if (out / "config.json").exists() and (out / "model.safetensors").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    revision = REVISION if source == SOURCE else None
    cfg = AutoConfig.from_pretrained(source, revision=revision)
    for k, v in TEXT.items():
        setattr(cfg.text_config, k, v)
    for k, v in VISION.items():
        setattr(cfg.vision_config, k, v)
    attr = "rope_parameters" if isinstance(getattr(cfg.text_config, "rope_parameters", None), dict) else "rope_scaling"
    setattr(cfg.text_config, attr, {**getattr(cfg.text_config, attr), "mrope_section": list(MROPE_SECTION)})
    torch.manual_seed(seed)
    model = Glm4vForConditionalGeneration(cfg).eval()
    try:
        model.generation_config = GenerationConfig.from_pretrained(source, revision=revision)
    except Exception:
        pass
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(source, revision=revision).save_pretrained(out)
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
