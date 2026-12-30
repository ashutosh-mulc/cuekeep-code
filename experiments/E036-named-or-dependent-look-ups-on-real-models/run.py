"""E036: which look-ups survive when the image is hidden from everything the model writes (pre-registered in README.md).

One condition is one model. Each picture is one row in results.jsonl, with every question at every access level
(cuekeep.analysis.lookup_access). Nothing is generated, so a picture takes 14 short passes.

A picture that fails is written to failed.jsonl and the others go on. The condition then ends as failed, so that
`./ck run E036` tries only the missing pictures again."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from cuekeep.analysis.lookup_access import measure_picture
from cuekeep.conditions.runner import model_revision
from cuekeep.data.lookups import picture
from cuekeep.models import get_adapter
from cuekeep.tracking.records import append_jsonl, read_jsonl
from cuekeep.tracking.run import _git


def main(cfg: dict, run) -> dict[str, Any]:
    """Measure every picture of one condition that is not done yet."""
    name = cfg["condition"]
    spec = dict(cfg["conditions"][name])
    if spec.get("kind") != "lookups":
        raise ValueError(f"condition {name}: kind must be lookups, got {spec.get('kind')!r}")
    extra = {} if spec["model"] == "main" else dict(cfg["models"][spec["model"]])
    model_cfg = {**cfg["model"], **extra}
    task = cfg["lookups"]
    seeds = range(int(task["first_seed"]), int(task["first_seed"]) + int(task["n_pictures"]))
    out = Path(run.dir)
    adapter = get_adapter(model_cfg, cfg["device"]).load()
    rc = {
        "condition": {**spec, "name": name},
        "experiment": out.parent.name,
        "run_dir": str(out),
        "n_items": len(seeds),
        "model_id": adapter.model_id,
        "model_revision": model_revision(adapter),
        "dtype": model_cfg.get("dtype"),
        "torch": torch.__version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "config": cfg,
    }
    if not (out / "run_config.json").exists():
        (out / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))
    res = out / "results.jsonl"
    done = {r["id"] for r in read_jsonl(res)[0]} if res.exists() else set()
    todo = [s for s in seeds if f"lookups-{s}" not in done]
    print(f"[E036] {name}: {len(done)} pictures done earlier, {len(todo)} to run", flush=True)
    t0, failed = time.time(), 0
    for k, seed in enumerate(todo, 1):
        err = None
        try:
            pic = picture(seed, int(task["n_boxes"]))
            row = measure_picture(adapter, pic, model_cfg.get("answer_opening", ""), tuple(task["cell"]))
        except Exception as e:  # one bad picture must not stop the others
            err = f"{type(e).__name__}: {str(e)[:300]}"
        if err:  # outside the except block, which still holds the GPU tensors
            failed += 1
            append_jsonl(out / "failed.jsonl", {"id": f"lookups-{seed}", "error": err})
            print(f"[E036] {name} picture {seed}: FAILED, {err}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not done and failed == k == 3:
                raise RuntimeError(f"the first 3 pictures all failed, the last with: {err}")
            continue
        append_jsonl(res, {**row, "condition": name})
        if k == 1 or k % 10 == 0 or k == len(todo):
            el = time.time() - t0
            left = el / k * (len(todo) - k) / 60
            print(f"[E036] {name} {k}/{len(todo)}: {el / k:.1f} s per picture, ~{left:.0f} min left", flush=True)
    if failed:  # a finished condition is never run again, so this one must not finish
        raise RuntimeError(f"{failed} of {len(seeds)} pictures failed (failed.jsonl). ./ck run E036 tries them again")
    return {"condition": name, "n": len(read_jsonl(res)[0])}
