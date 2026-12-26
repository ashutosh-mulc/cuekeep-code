"""The Qwen3-VL adapter for Hugging Face transformers 5.x: load the model, build inputs, find the image tokens
and generate. transformers is imported only when a model is loaded.

The image token span logic comes from TPRL's Qwen2.5-VL adapter, extended with the merged grid, and its
generate() indentation bug is fixed.

Decoding follows the model's own generation config by default. For Qwen3-VL-4B-Thinking (checked
2026-11-12) that means sampling with temperature 1.0, top_p 0.95 and top_k 20, with up to 40960 new tokens.
The gate experiments set decoding to greedy, so that two conditions differ only by what they change. The
"sample" mode draws tokens at the config's temperature, for a replication of a published setting (E029).
top_p and top_k then come from the config, or from the model's generation config when the config has none."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ..eval.metrics import PhaseTracker
from .base import VisualSpan, VLMAdapter


class Qwen3VLAdapter(VLMAdapter):
    """Qwen3-VL through transformers: loading, building inputs, finding the image tokens and generating."""
    def load(self) -> Qwen3VLAdapter:
        """Load the model and processor at the configured revision, and note the image token id and the end tokens."""
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = getattr(torch, self.cfg.get("dtype", "bfloat16"))
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=dtype,
            device_map=self.cfg.get("device_map", self.device),
            attn_implementation=self.cfg.get("attn_implementation", "sdpa"),
            revision=self.cfg.get("revision"),      # None: the hub's current main
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.cfg.get("revision"))
        self.merge = self.model.config.vision_config.spatial_merge_size
        self.image_token_id = self.model.config.image_token_id
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        return self

    # ---- memory accounting
    def kv_bytes_per_token(self) -> int:
        """Bytes one token takes in the key/value cache, summed over all layers (2 x layers x kv heads x head size x
        bytes per number)."""
        tc = self.model.config.text_config
        head_dim = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
        elt = torch.finfo(self.model.dtype).bits // 8
        return 2 * tc.num_hidden_layers * tc.num_key_value_heads * head_dim * elt

    def weight_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

    # ---- inputs
    def build_inputs(self, image, question: str, system: Optional[str] = None,
                     images_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """`images_kwargs`: per-call image-processor settings (E019's Downsample lowers the minimum pixel count)."""
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
        if system:
            messages.insert(0, self.system_message(system))
        extra = {"processor_kwargs": {"images_kwargs": images_kwargs}} if images_kwargs else {}
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **extra
        )
        return inputs.to(self.model.device)

    def system_message(self, system: str) -> Dict[str, Any]:
        """The system prompt as a chat message."""
        return {"role": "system", "content": [{"type": "text", "text": system}]}

    def visual_spans(self, inputs: Dict[str, Any]) -> List[VisualSpan]:
        """The start, end and merged grid of every image in the prompt. It raises if the token count does not match
        the grid."""
        ids = inputs["input_ids"][0]
        pos = torch.where(ids == self.image_token_id)[0].tolist()
        spans: List[VisualSpan] = []
        if not pos:
            return spans
        # Split the image-token positions into contiguous runs, one run per image.
        runs, start = [], pos[0]
        for a, b in zip(pos, pos[1:] + [None]):
            if b is None or b != a + 1:
                runs.append((start, a + 1))
                start = b
        grids = inputs["image_grid_thw"].tolist()
        if len(runs) != len(grids):
            raise ValueError(f"{len(runs)} image-token runs but {len(grids)} image grids")
        for (s, e), (t, h, w) in zip(runs, grids):
            gh, gw = h // self.merge, w // self.merge
            if (e - s) != t * gh * gw:
                raise ValueError(f"image span has {e - s} tokens but grid is {t}x{gh}x{gw}")
            spans.append(VisualSpan(s, e, gh, gw))
        return spans

    # ---- generation
    @torch.inference_mode()
    def generate(self, inputs: Dict[str, Any], seed: Optional[int] = None, **gen_kwargs) -> Dict[str, Any]:
        """Generate an answer for prepared inputs. Returns the text, the token ids, whether the token cap cut it
        off, and the time and memory it took."""
        max_new = int(self.cfg.get("max_new_tokens", 40960))
        gen: Dict[str, Any] = {"max_new_tokens": max_new}
        mode = self.cfg.get("decoding", "model_default")
        if mode == "greedy":
            gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        elif mode == "sample":
            t = self.cfg.get("temperature")
            if t is None or float(t) <= 0:
                raise ValueError("decoding: sample needs model.temperature > 0")
            gen.update(do_sample=True, temperature=float(t))
            gen.update({k: self.cfg[k] for k in ("top_p", "top_k") if self.cfg.get(k) is not None})
        elif mode != "model_default":
            raise ValueError(f"decoding must be model_default, greedy or sample, got {mode!r}")
        gen.update(gen_kwargs)
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        tracker = PhaseTracker(self.model.device).start()       # measures CUDA only if the model is on a GPU
        out = self.model.generate(**inputs, streamer=tracker, **gen)
        if tracker.t_end is None:          # streamer.end() not called by this transformers version
            tracker.end()
        new = out[0, inputs["input_ids"].shape[1]:]
        n_new = int(new.numel())
        truncated = n_new >= max_new and (n_new == 0 or int(new[-1]) not in self.eos_ids)
        return {
            "text": self.processor.decode(new, skip_special_tokens=True),
            "token_ids": new.detach().cpu(),
            "num_new_tokens": n_new,
            "truncated": bool(truncated),
            "seconds": tracker.seconds,
            "prefill_seconds": tracker.prefill_seconds,
            "prefill_peak_bytes": tracker.prefill_peak,
            "decode_peak_bytes": tracker.decode_peak,
            "start_alloc_bytes": tracker.start_alloc,
        }
