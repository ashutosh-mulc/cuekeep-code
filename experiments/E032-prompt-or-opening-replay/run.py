"""E032 on the server: what later reasoning inherits from the prompt and from the opening (pre-registered in README.md).

For each MathVerse Vision Dominant development problem, the model writes its own trace with the whole image (greedy, at
most 4,096 tokens). That trace is then replayed under every arm of cuekeep.analysis.replay_arms, in teacher forced passes.
Nothing is sampled after the trace, so an arm differs from the unmasked replay only by its mask.

One folder per condition (runs/E032-.../replay-qwen and replay-glm). Each problem is one row in results.jsonl, and the
token ids go to tokens.jsonl.gz. A problem that fails is written to failed.jsonl and the others go on. The condition then
ends as failed, so that `./ck run E032` tries only the missing problems again. If the first three problems all fail, it
stops at once, since the cause is then not the problem.

    ./ck smoke E032 --gpus 0        the first problems, to measure time and memory
    ./ck run E032 --gpus 0          both models, in two folders
    python experiments/E032-prompt-or-opening-replay/analyze.py runs/E032-prompt-or-opening-replay
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch

from cuekeep.analysis.replay_arms import ARMS, SPLIT_ARMS, replay_trace
from cuekeep.conditions.runner import model_revision, think_close_id
from cuekeep.data.mathverse import load_mathverse
from cuekeep.models import get_adapter
from cuekeep.tracking.records import append_jsonl, append_jsonl_gz, read_jsonl
from cuekeep.tracking.run import _git


def main(cfg: dict, run) -> Dict[str, Any]:
    """Generate and replay every problem of one condition that is not done yet."""
    name = cfg["condition"]
    spec = dict((cfg.get("conditions") or {})[name])
    if spec.get("kind") != "replay":
        raise ValueError(f"condition {name}: kind must be replay, got {spec.get('kind')!r}")
    model_cfg = dict(cfg["model"] if spec["model"] == "qwen" else cfg["models"][spec["model"]])
    model_cfg.update(decoding="greedy")                # the length limit is each model block's max_new_tokens
    out = Path(run.dir)
    items = load_mathverse({**cfg["datasets"][spec["dataset"]], "limit": int(spec["limit"])})
    print(f"[E032] {name}: {len(items)} problems", flush=True)
    adapter = get_adapter(model_cfg, cfg["device"]).load()
    close_id = think_close_id(adapter)
    rc = {"condition": {**spec, "name": name}, "experiment": out.parent.name, "run_dir": str(out),
          "n_items": len(items), "model_id": adapter.model_id, "model_revision": model_revision(adapter),
          "dtype": model_cfg.get("dtype"), "opening": cfg["opening"], "keep_ratio": cfg["keep_ratio"],
          "k_layer": cfg["k_layer"], "max_new_tokens": model_cfg["max_new_tokens"], "arms": list(ARMS + SPLIT_ARMS),
          "torch": torch.__version__, "git_commit": _git("rev-parse", "HEAD"),
          "git_dirty": bool(_git("status", "--porcelain")), "think_close_id": close_id, "config": cfg}
    try:
        import transformers
        rc["transformers"] = transformers.__version__
    except Exception:
        pass
    if not (out / "run_config.json").exists():
        (out / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))
    res = out / "results.jsonl"
    done = {r["id"] for r in read_jsonl(res)[0]} if res.exists() else set()
    todo = [(j, it) for j, it in enumerate(items) if it["id"] not in done]
    print(f"[E032] {name}: {len(done)} done earlier, {len(todo)} to run", flush=True)
    t0, failed = time.time(), 0
    for k, (j, it) in enumerate(todo, 1):
        err = None
        try:
            inputs = adapter.build_inputs(it["image"], it["question"], it.get("system"))
            t1 = time.time()
            with torch.no_grad():
                gen = adapter.generate(inputs)
            ids = [int(x) for x in gen["token_ids"].tolist()]
            if not ids:
                raise RuntimeError("the model generated no tokens")
            row = {"id": it["id"], "condition": name, "order": j, "capped": bool(gen["truncated"]),
                   "gen_s": round(time.time() - t1, 1),
                   **replay_trace(adapter, inputs, ids, close_id, cfg["opening"], cfg["keep_ratio"], cfg["k_layer"],
                                  cfg["profile_bin"], seed=j)}
        except Exception as e:                       # one bad problem must not stop the others
            err = f"{type(e).__name__}: {str(e)[:300]}"
        if err:                                      # outside the except block, which still holds the GPU tensors
            failed += 1
            append_jsonl(out / "failed.jsonl", {"id": it["id"], "condition": name, "order": j, "error": err})
            print(f"[E032] {name} {k}/{len(todo)} {it['id']}: FAILED, {err}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not done and failed == k == 3:
                raise RuntimeError(f"the first 3 problems all failed, the last with: {err}")
            continue
        append_jsonl_gz(out / "tokens.jsonl.gz", {"id": it["id"], "tokens": ids})   # before the row: a resume redoes both
        append_jsonl(res, row)
        el = time.time() - t0
        print(f"[E032] {name} {k}/{len(todo)} {it['id']}: T {row['T']}, agreement {row['agree']:.4f}, "
              f"elapsed {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)
    if failed:                                       # a finished condition is never run again, so this one must not finish
        raise RuntimeError(f"{failed} of {len(items)} problems failed (failed.jsonl). ./ck run E032 tries them again. "
                           "If they fail twice, send the report as it is")
    return {"condition": name, "n": len(read_jsonl(res)[0])}
