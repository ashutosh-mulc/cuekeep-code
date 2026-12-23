"""The key/value dump format shared by E001 (stand-in fidelity) and E003 (attention shift).

The image keys and values do not change during decoding, so they are stored once per sample and layer. The
text keys matter only through their total contribution to each query's attention, so each sampled step stores
a log sum and one mean value vector instead of all text keys (see pooling.summarize_other).

A dump is a folder of .pt files or a single file. Each file holds one unit dictionary or a list of them:
    sample_id, dataset : str      layer : int
    kind      "spread" (steps across the trace) or "dense" (consecutive steps)
    grid      (h, w), the merged token grid of the image
    rope      "post" or "pre": whether k was captured after or before position rotation
    k, v      [kvh, n_vis, d], the image keys and values at this layer
    steps     [S], the decode step of each sampled query
    q         [heads, S, d], the decode queries after normalisation and rotation
    other_lse [heads, S], log sum of the attention weights on all non image keys at that step
    other_out [heads, S, d], their weighted mean value
    attn_out  [heads, S, d], optional, the model's own attention output, used to check the capture

One unit takes about 4 KB per image token in bf16 for Qwen3-VL-4B, plus about 16 KB per sampled step. 8,000
image tokens and 64 steps come to about 34 MB."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, Union

import torch

from ..cache.pooling import summarize_other


def iter_dump(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Yield raw unit dicts from a dump directory (files in name order) or a single file, one file at a time."""
    path = Path(path)
    files = sorted(path.glob("*.pt")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no .pt files under {path}")
    for f in files:
        data = torch.load(f, map_location="cpu")
        for u in (data if isinstance(data, list) else [data]):
            yield u


def to_unit(u: Dict[str, Any], device: Union[str, torch.device] = "cpu") -> Dict[str, Any]:
    """Turn a raw unit into the grouped form the experiments use: k and v [kvh, n, d], q [kvh, Q, d], other_lse and
    other_out (or None), grid, the number of decode steps S, the stride between samples, kind and name.

    With grouped attention, query head h belongs to key head h // grp, so [heads, S, ...] becomes
    [kvh, grp x S, ...] and query j belongs to decode step j % S. Units that carry all text keys, as the synthetic
    generator writes them, are summarised here so both sources share one code path."""
    k, v = u["k"].to(device).float(), u["v"].to(device).float()
    kvh, _, d = k.shape
    q = u["q"].to(device).float()
    scale = d ** -0.5
    if u.get("text_k") is not None:                      # synthetic / legacy: text KV given, q grouped
        lse, out = summarize_other(q, u["text_k"].to(device), u["text_v"].to(device), scale)
        steps = int(u.get("steps_per_group", q.shape[1]))
    elif u.get("other_lse") is not None:                 # dump: per-head, per-step summaries
        heads, S, _ = q.shape
        if heads % kvh:
            raise ValueError(f"{heads} query heads do not divide into {kvh} KV heads")
        q = q.reshape(kvh, -1, d)
        lse = u["other_lse"].to(device).float().reshape(kvh, -1)
        out = u["other_out"].to(device).float().reshape(kvh, -1, u["other_out"].shape[-1])
        steps = S
    else:                                                # visual-only unit
        lse = out = None
        steps = int(u.get("steps_per_group", q.shape[1]))
    st = u.get("steps")
    stride = int(torch.as_tensor(st).diff().float().median()) if st is not None and len(st) > 1 else None
    kind = u.get("kind") or ("dense" if stride == 1 else "spread")   # dumps store kind, older units imply it
    name = u.get("name") or (f"{u.get('dataset', '?')}/{u.get('sample_id', '?')}/L{u.get('layer', '?')}"
                             f"/{u.get('rope', 'post')}/{kind}")
    return {"k": k, "v": v, "q": q, "other_lse": lse, "other_out": out, "grid": tuple(u["grid"]),
            "steps": steps, "stride": stride, "kind": kind, "name": name, "layer": u.get("layer"), "dataset": u.get("dataset"),
            "sample_id": u.get("sample_id")}
