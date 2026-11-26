"""Run one named condition over a list of items and write the shared output schema (gates G11–G13).

Every condition writes the same files into its run directory (runs/<E###>/<ts>-<tag>/):
  results.jsonl      one line per example (schema below); small, so it goes into the server report
  run_config.json    the condition, every flag, model id and revision, processor image settings, seed, git commit
  outputs.jsonl.gz   full generated text per example
  tokens.jsonl.gz    generated token ids per example (prefix checks in G13)
  steps.jsonl.gz     per-step logs, when the condition logs any (DSTP scores; G13 probe and entropy)
The .gz files stay on the server: encode_dir.sh keeps only .json/.jsonl/.yaml/.log.

results.jsonl schema (all conditions):
  id, condition (preset name), kind, keep_ratio, prediction (answer text after </think>, ≤ 300 chars),
  extracted_answer, correct, output_tokens, think_closed, hit_cap, wall_clock_s, peak_gpu_mem,
  visible_visual_frac (mean over decode steps of the fraction of visual tokens the step can see in the
  layers the condition masks; 1.0 when nothing is masked), visual_tokens, prompt_tokens, gold,
  plus item fields (dataset, arm, pair_id, role, ...) and condition fields (DSTP triggers, mask step, ...).

Pairing: every condition runs the same items in the same order, with greedy decoding, one seed, and the
processor's default image settings, so comparisons between conditions are paired by `id`.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .masking import DSTP, FastV, MaskPolicy, RegionMask, StepProbe, VisualKeyMasking
from .regions import bbox_to_cells, blank_like, random_rect_like, rect_positions

KINDS = ("full", "fastv", "dstp", "blank_image", "blank_image_mean", "region_mask")
ScoreFn = Callable[[Dict[str, Any], str], Dict[str, Any]]


# ----------------------------------------------------------------------------- condition registry

def mean_visible_fraction(run_dir: str) -> float:
    """Mean `visible_visual_frac` over a finished run's results (budget-matched FastV in G12)."""
    from ..tracking import REPO_ROOT

    base = Path(run_dir)
    path = (base if base.is_absolute() else REPO_ROOT / base) / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (keep_ratio_from_run must name a finished run directory)")
    vals = [json.loads(l)["visible_visual_frac"] for l in path.read_text().splitlines() if l.strip()]
    if not vals:
        raise ValueError(f"{path} has no rows")
    return sum(vals) / len(vals)


def resolve_condition(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The condition preset named by cfg['condition'], from cfg['conditions'], checked."""
    name = cfg.get("condition")
    presets = cfg.get("conditions") or {}
    if name not in presets:
        raise ValueError(f"unknown condition {name!r}; this config defines {sorted(presets)}")
    spec = dict(presets[name])
    spec["name"] = name
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError(f"condition {name}: kind must be one of {KINDS}, got {kind!r}")
    if kind in ("fastv", "dstp"):
        src = spec.get("keep_ratio_from_run")
        if src:
            spec["keep_ratio"] = round(mean_visible_fraction(src), 4)
            spec["keep_ratio_source"] = f"mean visible_visual_frac of {src}"
        if spec.get("keep_ratio") is None:
            raise ValueError(f"condition {name}: set keep_ratio, or keep_ratio_from_run=<run dir>")
    if kind == "region_mask" and spec.get("region") not in ("key", "random"):
        raise ValueError(f"condition {name}: region must be key or random")
    return spec


def transform_image(spec: Dict[str, Any], image):
    if spec["kind"] == "blank_image":
        return blank_like(image, "gray")
    if spec["kind"] == "blank_image_mean":
        return blank_like(image, "mean")
    return image


def key_region(item: Dict[str, Any], span) -> Optional[Dict[str, Any]]:
    """The item's evidence box as merged-grid cells and token positions (None if the item has no box)."""
    reg = item.get("region")
    if not reg:
        return None
    rect = bbox_to_cells(reg["bbox"], tuple(reg["img_size"]), span.grid_h, span.grid_w)
    return {"rect": rect, "positions": rect_positions(rect, span.start, span.grid_w)}


def build_policy(spec: Dict[str, Any], item: Dict[str, Any], span, prompt_len: int,
                 region: Optional[Dict[str, Any]]) -> Tuple[Optional[MaskPolicy], Dict[str, Any]]:
    kind = spec["kind"]
    visual = (span.start, span.end)
    if kind == "fastv":
        return FastV(visual, prompt_len, spec["keep_ratio"], spec.get("k_layer", 2)), {}
    if kind == "dstp":
        return DSTP(visual, prompt_len, spec["keep_ratio"], spec.get("k_layer", 2), spec.get("tau", 0.75),
                    spec.get("window", 20), spec.get("signal_layer")), {}
    if kind == "region_mask":
        if region is None:
            raise ValueError(f"{item['id']}: region_mask needs an item with a `region` box")
        if "mask_from_step" not in item:
            raise ValueError(f"{item['id']}: region_mask needs `mask_from_step` on the item")
        rect, overlaps = region["rect"], False
        if spec["region"] == "random":
            rect, overlaps = random_rect_like(region["rect"], span.grid_h, span.grid_w, item["id"])
        pos = rect_positions(rect, span.start, span.grid_w)
        info = {"region": spec["region"], "region_rect": list(rect), "region_tokens": len(pos),
                "random_overlaps_key": overlaps, "mask_from_step": int(item["mask_from_step"]),
                "mask_from_frac": item.get("mask_from_frac")}
        return RegionMask(visual, prompt_len, pos, int(item["mask_from_step"])), info
    return None, {}


# ----------------------------------------------------------------------------- helpers

def think_close_id(adapter) -> Optional[int]:
    tok = getattr(adapter.processor, "tokenizer", None)
    if tok is None:
        return None
    i = tok.convert_tokens_to_ids("</think>")
    return None if i is None or i == tok.unk_token_id else int(i)


def model_revision(adapter) -> Optional[str]:
    rev = getattr(adapter.model.config, "_commit_hash", None)
    if rev:
        return rev
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(adapter.model_id, "config.json")
        if isinstance(p, str) and "/snapshots/" in p:
            return p.split("/snapshots/")[1].split("/")[0]
    except Exception:
        pass
    return None


def processor_image_settings(adapter) -> Dict[str, Any]:
    ip = getattr(adapter.processor, "image_processor", None)
    out: Dict[str, Any] = {}
    for k in ("size", "min_pixels", "max_pixels", "patch_size", "merge_size", "temporal_patch_size"):
        v = getattr(ip, k, None)
        if v is not None:
            out[k] = dict(v) if hasattr(v, "keys") else (v if isinstance(v, (int, float, str)) else str(v))
    return out


def answer_part(text: str) -> str:
    return text.split("</think>")[-1].strip() if "</think>" in text else ""


def make_entropy_recorder():
    from transformers import LogitsProcessor

    class EntropyRecorder(LogitsProcessor):
        """Entropy (nats) of each step's next-token distribution, from the scores greedy decoding sees."""

        def __init__(self):
            self.values: List[torch.Tensor] = []

        def __call__(self, input_ids, scores):
            lp = torch.log_softmax(scores[0].float(), dim=-1)
            self.values.append(-(lp.exp() * lp.nan_to_num(0.0)).sum())
            return scores

        def result(self) -> List[float]:
            return [round(float(v), 5) for v in torch.stack(self.values).cpu()] if self.values else []

    return EntropyRecorder()


# ----------------------------------------------------------------------------- the loop

def run_condition(cfg: Dict[str, Any], run, items: List[Dict[str, Any]], score_fn: ScoreFn,
                  adapter=None) -> Dict[str, Any]:
    """Generate every item under cfg's condition; write the files above; return the run summary."""
    from ..models import get_adapter
    from ..tracking.run import _git

    spec = resolve_condition(cfg)
    if adapter is None:
        adapter = get_adapter(cfg["model"], cfg["device"]).load()
    if adapter.cfg.get("decoding") != "greedy":
        raise ValueError("gate conditions are paired comparisons: set model.decoding: greedy")
    cap = int(adapter.cfg.get("max_new_tokens"))
    close_id = think_close_id(adapter)
    probe_cfg = cfg.get("probe") or {}
    probe_layers = [l for l in probe_cfg.get("layers", []) if l < adapter.model.config.text_config.num_hidden_layers]
    out_dir = Path(run.dir)
    run_config = {
        "condition": spec, "experiment": out_dir.parent.name, "run_dir": str(out_dir),
        "model_id": adapter.model_id, "model_revision": model_revision(adapter),
        "decoding": adapter.cfg.get("decoding"), "max_new_tokens": cap, "dtype": adapter.cfg.get("dtype"),
        "attn_implementation": adapter.cfg.get("attn_implementation", "sdpa"),
        "processor_image": processor_image_settings(adapter), "seed": cfg.get("seed", 0),
        "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
        "n_items": len(items), "probe_layers": probe_layers, "torch": torch.__version__,
        "config": cfg,
    }
    try:
        import transformers
        run_config["transformers"] = transformers.__version__
    except Exception:
        pass
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))

    rows: List[Dict[str, Any]] = []
    t_start = time.time()
    with open(out_dir / "results.jsonl", "w") as fh, gzip.open(out_dir / "outputs.jsonl.gz", "wt") as fo, \
            gzip.open(out_dir / "tokens.jsonl.gz", "wt") as ft, gzip.open(out_dir / "steps.jsonl.gz", "wt") as fs:
        for j, item in enumerate(items):
            image = transform_image(spec, item["image"])
            inputs = adapter.build_inputs(image, item["question"], item.get("system"))
            spans = adapter.visual_spans(inputs)
            if len(spans) != 1:
                raise ValueError(f"{item['id']}: expected one image, got {len(spans)} visual spans")
            span = spans[0]
            P = int(inputs["input_ids"].shape[1])
            region = key_region(item, span)
            policy, cond_info = build_policy(spec, item, span, P, region)
            observers = []
            probe = entropy = None
            if probe_layers:
                probe = StepProbe((span.start, span.end), P, probe_layers, region["positions"] if region else None)
                observers.append(probe)
                entropy = make_entropy_recorder()
            gen_kwargs = {"logits_processor": [entropy]} if entropy is not None else {}
            t0 = time.perf_counter()
            with VisualKeyMasking(adapter.model, policy, observers) as hook:
                g = adapter.generate(inputs, seed=int(cfg.get("seed", 0)) * 1_000_003 + j, **gen_kwargs)
            wall = time.perf_counter() - t0
            ids = g["token_ids"].tolist()
            text = g["text"]
            sc = score_fn(item, text)
            peaks = [p for p in (g.get("prefill_peak_bytes"), g.get("decode_peak_bytes")) if p is not None]
            pol_sum = policy.summary() if policy is not None else {"visible_visual_frac": 1.0}
            row = {
                "id": item["id"], "condition": spec["name"], "kind": spec["kind"],
                "keep_ratio": spec.get("keep_ratio"),
                "prediction": answer_part(text)[:300], "extracted_answer": sc.get("pred"),
                "correct": bool(sc.get("correct")), "output_tokens": len(ids),
                "think_closed": (close_id in ids) if close_id is not None else ("</think>" in text),
                "hit_cap": bool(g["truncated"]), "wall_clock_s": round(wall, 3),
                "peak_gpu_mem": max(peaks) if peaks else None,
                "visible_visual_frac": round(float(pol_sum["visible_visual_frac"]), 5),
                "visual_tokens": span.num_tokens, "prompt_tokens": P, "grid": [span.grid_h, span.grid_w],
                "gold": item.get("answer"), "masked_calls": hook.masked_calls,
                **(item.get("row_extra") or {}), **cond_info,
                **{k: v for k, v in pol_sum.items() if k.startswith("dstp_") and k != "dstp_trigger_steps"},
                **{k: v for k, v in sc.items() if k not in ("pred", "correct")},
            }
            if region is not None:
                row["key_rect"] = list(region["rect"])
                row["key_tokens"] = len(region["positions"])
            ref = item.get("ref")
            if ref is not None:
                ref_ids = ref.get("tokens") or []
                t = int(item.get("mask_from_step", len(ids)))
                div = next((i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)
                if div is None and len(ids) != len(ref_ids):
                    div = min(len(ids), len(ref_ids))
                row.update(ref_answer=ref.get("pred"), ref_output_tokens=len(ref_ids), first_divergence=div,
                           prefix_match=(div is None or div >= t))
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            fo.write(json.dumps({"id": item["id"], "text": text}) + "\n")
            ft.write(json.dumps({"id": item["id"], "tokens": ids}) + "\n")
            steps: Dict[str, Any] = {}
            if isinstance(policy, DSTP):
                steps["dstp_scores"] = [[s, round(v, 5)] for s, v in policy.scores]
                steps["dstp_trigger_steps"] = policy.triggers
            if policy is not None:
                steps["visible"] = [round(v, 4) for v in policy.visible]
            if probe is not None:
                steps.update(probe.result())
                steps["entropy"] = entropy.result()
            if steps:
                fs.write(json.dumps({"id": item["id"], **steps}) + "\n")
            run.log(id=row["id"], correct=row["correct"], output_tokens=row["output_tokens"], hit_cap=row["hit_cap"],
                    visible_visual_frac=row["visible_visual_frac"], wall_clock_s=row["wall_clock_s"])   # compact; rows are in results.jsonl
            rows.append(row)

    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n if n else float("nan")
    return {
        "condition": spec["name"], "kind": spec["kind"], "keep_ratio": spec.get("keep_ratio"), "n": n,
        "accuracy": acc,
        "hit_cap_rate": sum(r["hit_cap"] for r in rows) / n if n else float("nan"),
        "think_closed_rate": sum(r["think_closed"] for r in rows) / n if n else float("nan"),
        "mean_output_tokens": sum(r["output_tokens"] for r in rows) / n if n else float("nan"),
        "mean_visible_visual_frac": sum(r["visible_visual_frac"] for r in rows) / n if n else float("nan"),
        "wall_clock_hours": (time.time() - t_start) / 3600,
    }
