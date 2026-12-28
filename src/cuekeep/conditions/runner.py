"""Run one condition over a list of items and save the results (used by gates G11 onwards).

Resuming
    A run folder (runs/<E###>/<condition>/) is reused when the run is started again. Items already in
    results.jsonl are skipped and the rest run. Each row records which attempt wrote it. A row is written
    after the item's .gz records, so a crash never leaves a row without its outputs.

Files in a run folder
    results.jsonl     one row per item, small enough to go into the server report
    run_config.json   the condition, all settings, model id and revision, image settings, seed, git commit
    outputs.jsonl.gz  the full generated text of each item
    tokens.jsonl.gz   the generated token ids (used by the prefix and loop checks)
    steps.jsonl.gz    per step logs, when there are any (DSTP scores, attention probe, entropy)
    The .gz files stay on the server unless the experiment lists them under report.include_gz.

Forced close (config forced_close: {budget, phrase}, E013)
    A trace that hit the token cap is continued until it answers. The row gains the forced_* fields. The
    normal fields are unchanged.

Main fields of a row
    id, condition, kind, keep_ratio
    prediction           the answer text after </think>, at most 300 characters
    extracted_answer, correct, gold
    output_tokens, think_closed, hit_cap, wall_clock_s, peak_gpu_mem
    visible_visual_frac  share of image tokens a step can see in the masked layers, averaged over the steps
    visible_by_cap       the same share over the first 1024, 2048, ... steps
    vp_*                 VisionPulse's settings, the mean share it kept (vp_share) and the mean visual mass
    visual_tokens, prompt_tokens, kept_tokens
    plus the item's own fields (dataset, arm, ...) and the condition's (DSTP triggers, mask step, ...)

Pairing
    Every condition runs the same items in the same order with one seed per item and the default image
    settings, so two conditions can be compared item by item through `id`. Decoding is greedy. A config can
    instead set model.decoding to "sample" together with allow_sampling: true, which E029 does to decode as
    the VisionPulse paper does. The pairing is then by item and seed only."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from ..eval.gate_stats import TOKEN_CAPS
from ..tracking.records import append_jsonl, append_jsonl_gz, read_jsonl, repair
from ..tracking.run import RunConfigChanged, read_json
from .masking import (
    DSTP,
    FastV,
    FastVCutoff,
    ImageOff,
    KeepSet,
    MaskPolicy,
    RegionMask,
    StepProbe,
    VisionPulse,
    VisualKeyMasking,
    divprune_keep,
    keep_count,
    random_keep,
)
from .positions import MODES as POSITION_MODES
from .positions import Repositioner
from .regions import bbox_to_cells, blank_like, random_rect_like, rect_positions

KINDS = (
    "full",
    "fastv",
    "dstp",
    "blank_image",
    "blank_image_mean",
    "region_mask",
    "random",
    "divprune",
    "downsample",
    "fastv_cutoff",
    "visionpulse",
    "image_off",
)
# Condition fields that name a text layer. Each must lie inside the model, or the condition would silently do nothing.
LAYER_FIELDS = ("k_layer", "rank_layer", "anchor_layer", "start_layer", "from_layer", "signal_layer")
SELECT_KINDS = ("random", "divprune")  # the kept set is chosen before the prefill (E016 to E020)
ScoreFn = Callable[[dict[str, Any], str], dict[str, Any]]


# ----------------------------------------------------------------------------- condition registry


def source_run_dir(src: str, cfg: dict[str, Any], run_dir: Path | None = None) -> Path:
    """The folder of a run that a config refers to. A bare name such as "dstp" means the run next to this one,
    with the same prefix. Anything else is a path, and runs/... is looked up in the runs folder."""
    from ..tracking import resolve_path

    if "/" not in str(src) and run_dir is not None:
        return Path(run_dir).parent / f"{cfg.get('run_prefix', '')}{src}"
    return resolve_path(src)


def require_finished(run_dir: Path, why: str) -> None:
    """Raise unless the run in run_dir completed. `why` says what needs it."""
    meta = read_json(Path(run_dir) / "meta.json")
    if meta is None:
        raise FileNotFoundError(f"{run_dir} does not exist ({why})")
    if meta.get("status") != "ok":
        rows, _ = read_jsonl(Path(run_dir) / "results.jsonl")
        n = (read_json(Path(run_dir) / "run_config.json") or {}).get("n_items", "?")
        raise RuntimeError(f"{run_dir} has not finished (status {meta.get('status')}, {len(rows)}/{n} items); {why}")


def visible_by_cap(visible: list[float]) -> dict[str, float]:
    """The mean visible image share over the first `cap` decode steps of one trace, for each token cap."""
    return {str(cap): round(sum(visible[:cap]) / len(visible[:cap]), 5) for cap in TOKEN_CAPS} if visible else {}


def mean_visible_fraction(run_dir: Path, cap: int | None = None) -> float:
    """The visible image share of a finished run, averaged over its problems. It sets the keep ratio of a
    budget matched FastV run. With `cap`, only the first `cap` decode steps of each trace count, so that the
    budgets match at the cap where the comparison is read."""
    require_finished(run_dir, "the matched budget needs the whole run")
    rows = read_jsonl(Path(run_dir) / "results.jsonl")[0]
    if not rows:
        raise ValueError(f"{run_dir}/results.jsonl has no rows")
    if cap is None:
        return sum(r["visible_visual_frac"] for r in rows) / len(rows)
    missing = [r["id"] for r in rows if str(cap) not in (r.get("visible_by_cap") or {})]
    if missing:
        raise ValueError(f"{run_dir}: {len(missing)} rows have no visible share at {cap} steps. Rerun it with --fresh.")
    return sum(r["visible_by_cap"][str(cap)] for r in rows) / len(rows)


def shares_by_item(run_dir: Path) -> tuple[dict[str, float], list[str]]:
    """The share of image tokens VisionPulse kept on each item of a finished run (vp_share). An item whose trace had
    no pruned step (the model answered with its first token) has none, and gets the mean of the others. Returns
    the shares and the ids that were filled this way."""
    require_finished(run_dir, "the per item budget needs the whole run")
    rows = read_jsonl(Path(run_dir) / "results.jsonl")[0]
    if not rows or any("vp_share" not in r for r in rows):
        raise ValueError(f"{run_dir} is not a finished VisionPulse run (keep_from_run needs vp_share in every row)")
    have = {r["id"]: float(r["vp_share"]) for r in rows if r["vp_share"] is not None}
    if not have:
        raise ValueError(f"{run_dir}: no item has a pruned step, so there is no budget to match")
    mean = sum(have.values()) / len(have)
    filled = sorted(r["id"] for r in rows if r["vp_share"] is None)
    return {**have, **{i: round(mean, 6) for i in filled}}, filled


def unsupported(cfg: dict[str, Any], spec: dict[str, Any]) -> str | None:
    """Why the runner cannot run this condition with this config, or None if it can. Called before the model is
    loaded, so a bad combination fails at once."""
    if cfg.get("forced_close") and spec.get("kind") == "dstp":
        return (
            f"condition {spec.get('name')}: forced_close does not support DSTP (its trigger state does not replay "
            "under teacher forcing); drop forced_close from the config or the DSTP condition from the run"
        )
    if cfg.get("forced_close") and spec.get("kind") == "visionpulse":
        return (
            f"condition {spec.get('name')}: forced_close does not support VisionPulse (its choice at each step "
            "does not replay under teacher forcing); drop forced_close or the VisionPulse condition"
        )
    if cfg.get("forced_close") and spec.get("positions"):
        return (
            f"condition {spec.get('name')}: forced_close does not renumber positions; drop forced_close from the "
            "config or the renumbered condition from the run"
        )
    plain = spec.get("kind") == "full" or (spec.get("kind") == "fastv" and spec.get("from_step") is None)
    if (cfg.get("probe") or {}).get("seen_mass") and not plain:
        return (
            f"condition {spec.get('name')}: probe.seen_mass is defined for full and plain fastv only, because "
            "other conditions change what is visible from step to step"
        )
    return None


def resolve_condition(cfg: dict[str, Any], run_dir: Path | None = None) -> dict[str, Any]:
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
    problem = unsupported(cfg, spec)
    if problem:
        raise ValueError(problem)
    src = spec.get("keep_from_run")
    if src:  # each item's budget is what a VisionPulse run kept on that item
        if kind not in ("fastv", "visionpulse"):
            raise ValueError(f"condition {name}: keep_from_run applies to fastv and visionpulse")
        d = source_run_dir(src, cfg, run_dir)
        spec["keep_by_id"], filled = shares_by_item(d)
        spec["keep_ratio"] = round(sum(spec["keep_by_id"].values()) / len(spec["keep_by_id"]), 4)
        spec["keep_ratio_source"] = f"per item vp_share of {d}"
        if filled:
            spec["keep_filled"] = filled
    if kind == "visionpulse":  # the paper's 10 % setting (Sections 5.2 and B.1) unless stated
        for k_, v_ in (("anchor_layer", 17), ("tau", 0.4), ("keep_min", 0.05), ("keep_max", 0.10)):
            spec.setdefault(k_, v_)
        if spec.get("start_layer") is None:
            spec["start_layer"] = spec["anchor_layer"]
    if kind == "image_off" and spec.get("from_layer") is None:
        raise ValueError(f"condition {name}: set from_layer")
    if kind in ("fastv", "dstp", "fastv_cutoff") and not src:
        src = spec.get("keep_ratio_from_run")
        if src:
            d = source_run_dir(src, cfg, run_dir)
            cap = spec.get("share_at_cap")
            spec["keep_ratio"] = round(mean_visible_fraction(d, cap), 4)
            spec["keep_ratio_source"] = f"mean visible image share of {d}" + (
                f" over the first {cap} decode steps" if cap else ""
            )
        if spec.get("keep_ratio") is None:
            raise ValueError(f"condition {name}: set keep_ratio, or keep_ratio_from_run=<run dir>")
    if spec.get("positions") is not None:
        if kind != "fastv" or spec.get("from_step") is not None:
            raise ValueError(f"condition {name}: positions applies to fastv without from_step")
        if spec["positions"] not in POSITION_MODES:
            raise ValueError(f"condition {name}: positions must be one of {POSITION_MODES}")
    if kind in SELECT_KINDS and not 0.0 < float(spec.get("keep_ratio") or 0) <= 1.0:
        raise ValueError(f"condition {name}: set keep_ratio in (0, 1]")
    if kind == "downsample" and spec.get("token_ratio_from_run"):  # as small as another run's mean visible share
        if spec.get("token_ratio") is not None:
            raise ValueError(f"condition {name}: set token_ratio or token_ratio_from_run, not both")
        d = source_run_dir(spec["token_ratio_from_run"], cfg, run_dir)
        cap = spec.get("share_at_cap")
        spec["token_ratio"] = round(mean_visible_fraction(d, cap), 4)
        spec["token_ratio_source"] = f"mean visible image share of {d}" + (
            f" over the first {cap} decode steps" if cap else ""
        )
    if kind == "downsample" and not 0.0 < float(spec.get("token_ratio") or 0) < 1.0:
        raise ValueError(f"condition {name}: set token_ratio in (0, 1), the share of visual tokens to keep")
    if kind == "region_mask" and spec.get("region") not in ("key", "random", "image"):
        raise ValueError(f"condition {name}: region must be key, random or image (every visual token)")
    return spec


def transform_image(spec: dict[str, Any], image):
    """The image the condition feeds to the model: blank for the blank image conditions, otherwise unchanged."""
    if spec["kind"] == "blank_image":
        return blank_like(image, "gray")
    if spec["kind"] == "blank_image_mean":
        return blank_like(image, "mean")
    return image


def key_region(item: dict[str, Any], span) -> dict[str, Any] | None:
    """The item's evidence box as merged-grid cells and token positions (None if the item has no box)."""
    reg = item.get("region")
    if not reg:
        return None
    rect = bbox_to_cells(reg["bbox"], tuple(reg["img_size"]), span.grid_h, span.grid_w)
    return {"rect": rect, "positions": rect_positions(rect, span.start, span.grid_w)}


def item_seed(item_id: str, seed: int = 0) -> int:
    """A stable per-item seed (the same on every machine and Python run)."""
    import zlib

    return zlib.crc32(f"{seed}:{item_id}".encode()) & 0x7FFFFFFF


def build_policy(
    spec: dict[str, Any], item: dict[str, Any], span, prompt_len: int, region: dict[str, Any] | None, features=None
) -> tuple[MaskPolicy | None, dict[str, Any]]:
    """The masking policy for one item, and the fields to add to its row. (None, {}) means nothing is hidden."""
    kind = spec["kind"]
    visual = (span.start, span.end)
    if kind in SELECT_KINDS:
        n = span.end - span.start
        keep_n = keep_count(n, spec["keep_ratio"])
        if kind == "random":
            keep = random_keep(n, keep_n, item_seed(item["id"], int(spec.get("seed", 0))))
        else:
            if features is None or features.shape[0] != n:
                raise ValueError(f"{item['id']}: divprune needs the projector output for the {n} visual tokens")
            keep = divprune_keep(features, keep_n)
        return KeepSet(visual, prompt_len, keep, spec.get("k_layer", 2)), {}
    ratio = None  # a per item budget, taken from a VisionPulse run (keep_from_run)
    if spec.get("keep_by_id") is not None:
        if item["id"] not in spec["keep_by_id"]:
            raise ValueError(f"{item['id']}: {spec['keep_ratio_source']} has no such item")
        ratio = float(spec["keep_by_id"][item["id"]])
    if kind == "fastv":  # from_step N: the prompt and the first N steps see the whole image
        n = spec.get("from_step")
        info = {} if n is None else {"pruned_from_step": int(n)}
        if ratio is not None:
            info["keep_ratio_item"] = ratio
        return (
            FastV(
                visual,
                prompt_len,
                spec["keep_ratio"] if ratio is None else ratio,
                spec.get("k_layer", 2),
                n,
                spec.get("rank_layer"),
            ),
            info,
        )
    if kind == "visionpulse":
        lo, hi = (spec["keep_min"], spec["keep_max"]) if ratio is None else (ratio, ratio)
        return (
            VisionPulse(visual, prompt_len, spec["anchor_layer"], spec["tau"], lo, hi, spec["start_layer"]),
            {} if ratio is None else {"keep_ratio_item": ratio},
        )
    if kind == "image_off":
        return ImageOff(visual, prompt_len, spec["from_layer"], spec.get("from_step", 1)), {}
    if kind == "dstp":
        return DSTP(
            visual,
            prompt_len,
            spec["keep_ratio"],
            spec.get("k_layer", 2),
            spec.get("tau", 0.75),
            spec.get("window", 20),
            spec.get("signal_layer"),
            spec.get("reselect", "per_set"),
            spec.get("apply_from", "next"),
        ), {}
    if kind == "fastv_cutoff":  # FastV, then the whole image hidden from the item's step (E022)
        if "mask_from_step" not in item:
            raise ValueError(f"{item['id']}: fastv_cutoff needs `mask_from_step` on the item")
        info = {"mask_from_step": int(item["mask_from_step"]), "mask_from_frac": item.get("mask_from_frac")}
        return FastVCutoff(
            visual, prompt_len, spec["keep_ratio"], int(item["mask_from_step"]), spec.get("k_layer", 2)
        ), info
    if kind == "region_mask" and spec["region"] == "image":
        if "mask_from_step" not in item:
            raise ValueError(f"{item['id']}: region_mask needs `mask_from_step` on the item")
        pos = list(range(span.start, span.end))
        info = {
            "region": "image",
            "region_tokens": len(pos),
            "mask_from_step": int(item["mask_from_step"]),
            "mask_from_frac": item.get("mask_from_frac"),
        }
        return RegionMask(visual, prompt_len, pos, int(item["mask_from_step"])), info
    if kind == "region_mask":
        if region is None:
            raise ValueError(f"{item['id']}: region_mask needs an item with a `region` box")
        if "mask_from_step" not in item:
            raise ValueError(f"{item['id']}: region_mask needs `mask_from_step` on the item")
        rect, overlaps = region["rect"], False
        if spec["region"] == "random":
            rect, overlaps = random_rect_like(region["rect"], span.grid_h, span.grid_w, item["id"])
        pos = rect_positions(rect, span.start, span.grid_w)
        info = {
            "region": spec["region"],
            "region_rect": list(rect),
            "region_tokens": len(pos),
            "random_overlaps_key": overlaps,
            "mask_from_step": int(item["mask_from_step"]),
            "mask_from_frac": item.get("mask_from_frac"),
        }
        return RegionMask(visual, prompt_len, pos, int(item["mask_from_step"])), info
    return None, {}


# ----------------------------------------------------------------------------- helpers


def think_close_id(adapter) -> int | None:
    tok = getattr(adapter.processor, "tokenizer", None)
    if tok is None:
        return None
    i = tok.convert_tokens_to_ids("</think>")
    return None if i is None or i == tok.unk_token_id else int(i)


def _rate(values) -> float | None:
    """The share of True among the values that are not None. None when every value is None, as for think_closed
    with a model that has no thinking phase."""
    v = [bool(x) for x in values if x is not None]
    return sum(v) / len(v) if v else None


def model_revision(adapter) -> str | None:
    """The Hugging Face commit of the loaded model, so a result can be tied to exact weights. None if unknown."""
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


def _sampling_settings(adapter) -> dict[str, Any]:
    """The sampling settings in force: the config's, else the model's own generation config."""
    own = getattr(adapter.model, "generation_config", None)
    pick = lambda k: adapter.cfg[k] if adapter.cfg.get(k) is not None else getattr(own, k, None)
    return {k: pick(k) for k in ("temperature", "top_p", "top_k", "repetition_penalty")}


def processor_image_settings(adapter) -> dict[str, Any]:
    """The image processor's size settings, which are written into the run's config file."""
    ip = getattr(adapter.processor, "image_processor", None)
    out: dict[str, Any] = {}
    for k in ("size", "min_pixels", "max_pixels", "patch_size", "merge_size", "temporal_patch_size"):
        v = getattr(ip, k, None)
        if v is not None:
            out[k] = dict(v) if hasattr(v, "keys") else (v if isinstance(v, (int, float, str)) else str(v))
    return out


# Qwen's documented thinking-budget close (Qwen3 model card): end the thinking with this sentence, then </think>.
FORCE_PHRASE = (
    "Considering the limited time by the user, I have to give the solution based on the thinking directly now."
)


def force_close(
    adapter,
    spec: dict[str, Any],
    item: dict[str, Any],
    span,
    prompt_len: int,
    region: dict[str, Any] | None,
    inputs: dict[str, Any],
    ids: list[int],
    close_id: int | None,
    fc: dict[str, Any],
) -> dict[str, Any]:
    """Continue a trace that hit the token cap until it gives an answer (E013, a secondary readout).

    If the model was still thinking, FORCE_PHRASE and </think> are appended and the answer is generated with a
    separate budget. If thinking had closed but the answer was cut off, the answer is simply continued.

    The condition stays in force. The prompt, the cut trace and the appended text are prefilled again under a
    fresh copy of the condition's policy, so the image stays hidden or pruned exactly as before. Decoding is
    greedy and no step logs are written for this part."""
    if spec["kind"] == "dstp":
        raise ValueError("forced_close does not support DSTP: its trigger state does not replay under teacher forcing")
    tok = adapter.processor.tokenizer
    budget = int(fc.get("budget", 1024))
    in_thinking = (close_id not in ids) if close_id is not None else True
    appended = (
        tok.encode(fc.get("phrase", FORCE_PHRASE) + "\n</think>\n\n", add_special_tokens=False) if in_thinking else []
    )
    from ..analysis.capture import pad_like_input_ids

    base = inputs["input_ids"]
    extra = torch.tensor([list(ids) + appended], dtype=base.dtype, device=base.device)
    new_inputs = pad_like_input_ids(dict(inputs), torch.cat([base, extra], dim=1))
    policy, _ = build_policy(spec, item, span, prompt_len, region)
    t0 = time.perf_counter()
    with VisualKeyMasking(adapter.model, policy), torch.inference_mode():
        out = adapter.model.generate(
            **new_inputs, max_new_tokens=budget, do_sample=False, temperature=None, top_p=None, top_k=None
        )
    new = out[0, new_inputs["input_ids"].shape[1] :].tolist()
    eos = set(getattr(adapter, "eos_ids", ()) or ())
    return {
        "mode": "thinking" if in_thinking else "answer",
        "appended": appended,
        "new": new,
        "full_text": adapter.processor.decode(list(ids) + appended + new, skip_special_tokens=True),
        "text": adapter.processor.decode(appended + new, skip_special_tokens=True),
        "hit_budget": len(new) >= budget and (not new or new[-1] not in eos),
        "seconds": time.perf_counter() - t0,
    }


def answer_part(text: str, whole: bool = False) -> str:
    """The text after </think>, or nothing if thinking never closed. whole=True is for models without a thinking
    phase (Qwen3-VL-Instruct), where the whole output is the answer."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip() if whole else ""


def downsample_grid(grid_h: int, grid_w: int, ratio: float) -> tuple[int, int]:
    """The merged-token grid closest to `ratio` of the full grid's token count, each side within one cell of the
    side scaled by √ratio (ties go to the aspect ratio closest to the full grid's)."""
    import math

    r = math.sqrt(float(ratio))
    target = float(ratio) * grid_h * grid_w

    def sides(n):
        x = n * r
        return [v for v in range(max(1, math.floor(x) - 1), math.ceil(x) + 2) if abs(v - x) <= 1] or [1]

    cands = [(h, w) for h in sides(grid_h) for w in sides(grid_w)]
    return min(cands, key=lambda c: (abs(c[0] * c[1] - target), abs(c[1] / c[0] - grid_w / grid_h)))


def downsample_image(image, grid_h: int, grid_w: int, ratio: float, factor: int):
    """Shrink the image so the encoder produces about `ratio` of the original number of tokens. The whole image is
    still covered, at lower resolution. factor is the number of pixels per merged token on each side."""
    from PIL import Image as PILImage

    gh, gw = downsample_grid(grid_h, grid_w, ratio)
    return image.convert("RGB").resize((gw * factor, gh * factor), PILImage.BICUBIC), (gh, gw)


def projector_output(adapter, inputs) -> torch.Tensor:
    """The visual tokens as the LLM receives them (the vision tower's merger output), [n_vis, d], for DivPrune."""
    with torch.inference_mode():
        out = adapter.model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
    feats = out.pooler_output if hasattr(out, "pooler_output") else out[0]
    return feats[0] if isinstance(feats, (list, tuple)) else feats


def box_coverage(keep: torch.Tensor, rect, grid_w: int) -> dict[str, Any]:
    """How much of the evidence box a kept set covers, for the kept token maps of E016 to E020.

    Returns the kept share of the box, of its interior cells, of its border cells (the outermost row and
    column) and of everything outside the box."""
    r0, r1, c0, c1 = (int(v) for v in rect)
    k = keep.detach().to("cpu", torch.bool).view(-1, grid_w)
    box = torch.zeros_like(k)
    box[r0:r1, c0:c1] = True
    inner = torch.zeros_like(k)
    if r1 - r0 > 2 and c1 - c0 > 2:
        inner[r0 + 1 : r1 - 1, c0 + 1 : c1 - 1] = True
    ring = box & ~inner

    def share(m):
        n = int(m.sum())
        return round(float(k[m].float().mean()), 4) if n else None

    return {
        "cover_box": share(box),
        "cover_interior": share(inner),
        "cover_border": share(ring),
        "cover_outside": share(~box),
        "box_cells": int(box.sum()),
        "interior_cells": int(inner.sum()),
    }


def make_entropy_recorder():
    """A logits processor that records the entropy of each step's next token distribution. It is built on demand so
    that importing this module does not need transformers."""
    from transformers import LogitsProcessor

    class EntropyRecorder(LogitsProcessor):
        """Entropy (nats) of each step's next-token distribution, from the scores greedy decoding sees."""

        def __init__(self):
            self.values: list[torch.Tensor] = []

        def __call__(self, input_ids, scores):
            lp = torch.log_softmax(scores[0].float(), dim=-1)
            self.values.append(-(lp.exp() * lp.nan_to_num(0.0)).sum())
            return scores

        def result(self) -> list[float]:
            return [round(float(v), 5) for v in torch.stack(self.values).cpu()] if self.values else []

    return EntropyRecorder()


# ----------------------------------------------------------------------------- the loop

# Settings that change the model's output. A resumed run must have the same ones.
SAME_ON_RESUME = ("model_id", "model_revision", "decoding", "max_new_tokens", "dtype", "seed", "sampling")


def _resume_state(out_dir: Path, run_config: dict[str, Any], items: list[dict[str, Any]]) -> set:
    """The ids of the items already finished in this folder. Refuses to resume if the condition or the settings
    changed, and trims the .gz files back to the finished items."""
    rows, clean = read_jsonl(out_dir / "results.jsonl")
    if not rows and not (out_dir / "run_config.json").exists():
        return set()
    old = read_json(out_dir / "run_config.json") or {}
    now = json.loads(json.dumps(run_config["condition"], default=str))
    if old.get("condition") and old["condition"] != now:
        raise RunConfigChanged(
            f"{out_dir}: the condition resolved differently from the earlier attempt\n"
            f"  before: {old['condition']}\n  now:    {now}\n"
            "Start it over with --fresh if that is intended."
        )
    changed = [
        k
        for k in SAME_ON_RESUME
        if old.get(k) is not None and run_config.get(k) is not None and old[k] != run_config[k]
    ]
    if changed:
        raise RunConfigChanged(
            f"{out_dir}: {', '.join(changed)} differ from the earlier attempt\n"
            + "".join(f"  {k}: {old[k]} then, {run_config[k]} now\n" for k in changed)
            + "Rows made with different settings cannot be mixed. Start it over with --fresh."
        )
    done = {r["id"] for r in rows}
    unknown = done - {it["id"] for it in items}
    if unknown:
        raise RunConfigChanged(
            f"{out_dir}: results.jsonl has {len(unknown)} items this config does not select "
            f"(e.g. {sorted(unknown)[:3]}). Start it over with --fresh."
        )
    if not clean:
        repair(out_dir / "results.jsonl", done)
        print("[runner] results.jsonl ended in a half-written line (a crash); dropped it")
    for f in ("outputs.jsonl.gz", "tokens.jsonl.gz", "steps.jsonl.gz"):
        dropped = repair(out_dir / f, done)
        if dropped:
            print(f"[runner] {f}: dropped {dropped} record(s) of unfinished items")
    return done


def _one_span(adapter, inputs, item):
    spans = adapter.visual_spans(inputs)
    if len(spans) != 1:
        raise ValueError(f"{item['id']}: expected one image, got {len(spans)} visual spans")
    return spans[0]


def _hours(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def run_condition(
    cfg: dict[str, Any], run, items: list[dict[str, Any]], score_fn: ScoreFn, adapter=None
) -> dict[str, Any]:
    """Generate every item under the configured condition and write the run files. Items finished by an earlier
    attempt are skipped. Returns a summary over all attempts."""
    from ..models import get_adapter
    from ..tracking.run import _git

    out_dir = Path(run.dir)
    spec = resolve_condition(cfg, out_dir)
    if adapter is None:
        print(f"[runner] loading {cfg['model']['id']} ...", flush=True)
        adapter = get_adapter(cfg["model"], cfg["device"]).load()
    if hasattr(run, "update_attempt"):
        run.update_attempt(loaded=time.strftime("%Y-%m-%dT%H:%M:%S"))
    mode = adapter.cfg.get("decoding")
    if mode != "greedy" and not (mode == "sample" and cfg.get("allow_sampling")):
        raise ValueError(
            "gate conditions are paired comparisons: set model.decoding: greedy (or decoding: sample "
            "together with allow_sampling: true)"
        )
    n_layers = int(adapter.model.config.text_config.num_hidden_layers)
    for f in LAYER_FIELDS:
        if spec.get(f) is not None and not 0 <= int(spec[f]) < n_layers:
            raise ValueError(f"condition {spec['name']}: {f}={spec[f]} is outside the model's {n_layers} text layers")
    cap = int(adapter.cfg.get("max_new_tokens"))
    close_id = think_close_id(adapter)
    probe_cfg = cfg.get("probe") or {}
    probe_layers = [l for l in probe_cfg.get("layers", []) if l < adapter.model.config.text_config.num_hidden_layers]
    run_config = {
        "condition": spec,
        "experiment": out_dir.parent.name,
        "run_dir": str(out_dir),
        "model_id": adapter.model_id,
        "model_revision": model_revision(adapter),
        "decoding": adapter.cfg.get("decoding"),
        "max_new_tokens": cap,
        "dtype": adapter.cfg.get("dtype"),
        "attn_implementation": adapter.cfg.get("attn_implementation", "sdpa"),
        "processor_image": processor_image_settings(adapter),
        "seed": cfg.get("seed", 0),
        "sampling": _sampling_settings(adapter) if mode == "sample" else None,
        "n_text_layers": n_layers,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "n_items": len(items),
        "probe_layers": probe_layers,
        "torch": torch.__version__,
        "config": cfg,
    }
    try:
        import transformers

        run_config["transformers"] = transformers.__version__
    except Exception:
        pass
    done = _resume_state(out_dir, run_config, items)
    if not (out_dir / "run_config.json").exists():
        (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    attempt = getattr(run, "attempt", 1)
    todo = [j for j, it in enumerate(items) if it["id"] not in done]
    tag = f"[{spec['name']}]"
    print(f"{tag} {len(items)} items: {len(done)} done earlier, {len(todo)} to run (attempt {attempt})", flush=True)

    t_start = time.time()
    for k, j in enumerate(todo, 1):
        item = items[j]
        image = transform_image(spec, item["image"])
        ds_info: dict[str, Any] = {}
        if spec["kind"] == "downsample":  # the full image's grid first, then the smaller image
            full_span = _one_span(adapter, adapter.build_inputs(image, item["question"], item.get("system")), item)
            factor = int(adapter.model.config.vision_config.patch_size) * int(adapter.merge)
            image, target = downsample_image(image, full_span.grid_h, full_span.grid_w, spec["token_ratio"], factor)
            ds_info = {
                "full_visual_tokens": full_span.num_tokens,
                "full_grid": [full_span.grid_h, full_span.grid_w],
                "target_grid": list(target),
                "image_size_fed": list(image.size),
            }
            # The processor scales a small image back up to its minimum pixel count (65,536 pixels, 64 tokens for
            # Qwen3-VL), which would undo the downsampling. So the minimum is lowered for this image.
            size = adapter.processor.image_processor.size
            floor = min(int(size["shortest_edge"]), image.size[0] * image.size[1])
            img_kwargs = {"size": {"shortest_edge": floor, "longest_edge": int(size["longest_edge"])}}
            ds_info["min_pixels_fed"] = floor
        inputs = adapter.build_inputs(
            image, item["question"], item.get("system"), **({"images_kwargs": img_kwargs} if ds_info else {})
        )
        span = _one_span(adapter, inputs, item)
        P = int(inputs["input_ids"].shape[1])
        region = key_region(item, span)
        feats = projector_output(adapter, inputs) if spec["kind"] == "divprune" else None
        policy, cond_info = build_policy(spec, item, span, P, region, feats)
        cond_info = {**cond_info, **ds_info}
        observers = []
        probe = entropy = None
        if probe_layers:
            # key_mass: attention on the item's key region (G13), or on the whole image (probe.mass_on: image, G14)
            mass_on = (
                list(range(span.start, span.end))
                if probe_cfg.get("mass_on") == "image"
                else (region["positions"] if region else None)
            )
            probe = StepProbe(
                (span.start, span.end),
                P,
                probe_layers,
                mass_on,
                policy=policy if isinstance(policy, FastV) else None,
                record_seen=bool(probe_cfg.get("seen_mass")),
            )
            observers.append(probe)
            entropy = make_entropy_recorder()
        gen_kwargs = {"logits_processor": [entropy]} if entropy is not None else {}
        renumber = (
            Repositioner(adapter.model, policy, span, spec["positions"], spec.get("k_layer", 2))
            if spec.get("positions")
            else None
        )
        t0 = time.perf_counter()
        with VisualKeyMasking(adapter.model, policy, observers) as hook, renumber or nullcontext():
            g = adapter.generate(inputs, seed=int(cfg.get("seed", 0)) * 1_000_003 + j, **gen_kwargs)
        wall = time.perf_counter() - t0
        if renumber is not None:
            cond_info.update(position_mode=spec["positions"], **renumber.info)
        ids = g["token_ids"].tolist()
        text = g["text"]
        sc = score_fn(item, text)
        peaks = [p for p in (g.get("prefill_peak_bytes"), g.get("decode_peak_bytes")) if p is not None]
        pol_sum = policy.summary() if policy is not None else {"visible_visual_frac": 1.0}
        if ds_info:  # downsampled: every step sees this share of the full tokens
            pol_sum["visible_visual_frac"] = span.num_tokens / ds_info["full_visual_tokens"]
        kept = getattr(policy, "keep", None)  # FastV's prefill set, a fixed set, or DSTP's base set
        if kept is not None:
            cond_info["kept_tokens"] = int(kept.sum())
        if kept is not None and region is not None:
            cond_info.update(box_coverage(kept, region["rect"], span.grid_w))
        forced_row: dict[str, Any] = {}
        fcr = None
        if cfg.get("forced_close"):  # a second readout, the fields above do not change
            forced_row = {
                "forced": False,
                "forced_mode": None,
                "forced_answer": None,
                "forced_correct": None,
                "forced_parsed": None,
                "forced_tokens": None,
                "forced_hit_budget": None,
            }
            if g["truncated"]:
                fcr = force_close(adapter, spec, item, span, P, region, inputs, ids, close_id, cfg["forced_close"])
                fsc = score_fn(item, fcr["full_text"])
                forced_row = {
                    "forced": True,
                    "forced_mode": fcr["mode"],
                    "forced_answer": fsc.get("pred"),
                    "forced_correct": bool(fsc.get("correct")),
                    "forced_parsed": bool(fsc.get("parsed", fsc.get("pred") is not None)),
                    "forced_tokens": len(fcr["new"]),
                    "forced_appended_tokens": len(fcr["appended"]),
                    "forced_hit_budget": bool(fcr["hit_budget"]),
                    "forced_wall_clock_s": round(fcr["seconds"], 3),
                }
        row = {
            "id": item["id"],
            "condition": spec["name"],
            "kind": spec["kind"],
            "keep_ratio": spec.get("keep_ratio"),
            "prediction": answer_part(text, bool(item.get("answer_whole")))[:300],
            "extracted_answer": sc.get("pred"),
            "correct": bool(sc.get("correct")),
            "output_tokens": len(ids),
            "think_closed": (
                None
                if item.get("answer_whole")
                # no thinking phase (Instruct): n/a
                else (close_id in ids)
                if close_id is not None
                else ("</think>" in text)
            ),
            "hit_cap": bool(g["truncated"]),
            "wall_clock_s": round(wall, 3),
            "peak_gpu_mem": max(peaks) if peaks else None,
            "visible_visual_frac": round(float(pol_sum["visible_visual_frac"]), 5),
            # A condition that hides nothing sees the same share at every step.
            "visible_by_cap": (
                visible_by_cap(policy.visible)
                if policy is not None
                else {str(c): round(float(pol_sum["visible_visual_frac"]), 5) for c in TOKEN_CAPS}
            ),
            "visual_tokens": span.num_tokens,
            "prompt_tokens": P,
            "grid": [span.grid_h, span.grid_w],
            "gold": item.get("answer"),
            "masked_calls": hook.masked_calls,
            "attempt": attempt,
            **(item.get("row_extra") or {}),
            **cond_info,
            **forced_row,
            **{k_: v for k_, v in pol_sum.items() if k_.startswith(("dstp_", "vp_")) and k_ != "dstp_trigger_steps"},
            **{k_: v for k_, v in sc.items() if k_ not in ("pred", "correct")},
        }
        if region is not None:
            row["key_rect"] = list(region["rect"])
            row["key_tokens"] = len(region["positions"])
        ref = item.get("ref")
        if ref is not None:
            ref_ids = ref.get("tokens")
            row.update(
                ref_answer=ref.get("pred"),
                ref_output_tokens=int(ref["output_tokens"])
                if ref.get("output_tokens") is not None
                else len(ref_ids or []),
            )
            if ref_ids is None:  # the reference run's token ids are not available
                row.update(first_divergence=None, prefix_match=None)
            else:
                t = int(item.get("mask_from_step", len(ids)))
                div = next((i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)
                if div is None and len(ids) != len(ref_ids):
                    div = min(len(ids), len(ref_ids))
                row.update(first_divergence=div, prefix_match=(div is None or div >= t))
        steps: dict[str, Any] = {}
        if isinstance(policy, DSTP):
            steps["dstp_scores"] = [[s_, round(v, 5)] for s_, v in policy.scores]
            steps["dstp_trigger_steps"] = policy.triggers
        if isinstance(policy, VisionPulse):
            steps["vp_counts"] = policy.counts
            steps["vp_masses"] = [round(v, 5) for v in policy.masses]
        if policy is not None:
            steps["visible"] = [round(v, 4) for v in policy.visible]
        if kept is not None:
            steps["kept"] = torch.nonzero(kept.detach().cpu()).flatten().tolist()  # the kept-token map (grid order)
        if probe is not None:
            steps.update(probe.result())
            steps["entropy"] = entropy.result()
        # The .gz records first, the results row last: the row marks the item as done.
        append_jsonl_gz(
            out_dir / "outputs.jsonl.gz",
            {"id": item["id"], "text": text, **({"forced_text": fcr["text"]} if fcr else {})},
        )
        append_jsonl_gz(
            out_dir / "tokens.jsonl.gz",
            {"id": item["id"], "tokens": ids, **({"forced_ids": fcr["appended"] + fcr["new"]} if fcr else {})},
        )
        if steps:
            append_jsonl_gz(out_dir / "steps.jsonl.gz", {"id": item["id"], **steps})
        append_jsonl(out_dir / "results.jsonl", row)
        run.log(
            id=row["id"],
            correct=row["correct"],
            output_tokens=row["output_tokens"],
            hit_cap=row["hit_cap"],
            visible_visual_frac=row["visible_visual_frac"],
            wall_clock_s=row["wall_clock_s"],
        )  # a short log line, the full row is in results.jsonl
        per = (time.time() - t_start) / k
        forced_note = (
            f"; forced close: {'right' if row['forced_correct'] else 'wrong'}, {row['forced_tokens']} tokens"
            if row.get("forced")
            else ""
        )
        print(
            f"{tag} {len(done) + k}/{len(items)} {item['id']}: {'right' if row['correct'] else 'wrong'}, "
            f"{len(ids)} tokens{' (hit cap)' if row['hit_cap'] else ''}{forced_note}, {wall:.0f} s; "
            f"about {_hours(per * (len(todo) - k))} left",
            flush=True,
        )

    rows, _ = read_jsonl(out_dir / "results.jsonl")
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n if n else float("nan")
    return {
        "condition": spec["name"],
        "kind": spec["kind"],
        "keep_ratio": spec.get("keep_ratio"),
        "n": n,
        "accuracy": acc,
        "hit_cap_rate": sum(r["hit_cap"] for r in rows) / n if n else float("nan"),
        "think_closed_rate": _rate(r["think_closed"] for r in rows),  # None for a model without a thinking phase
        "mean_output_tokens": sum(r["output_tokens"] for r in rows) / n if n else float("nan"),
        "mean_visible_visual_frac": sum(r["visible_visual_frac"] for r in rows) / n if n else float("nan"),
        "generation_hours": sum(r["wall_clock_s"] for r in rows) / 3600,
        "wall_clock_hours_this_attempt": (time.time() - t_start) / 3600,
        "attempts": sorted({r.get("attempt", 1) for r in rows}),
    }
