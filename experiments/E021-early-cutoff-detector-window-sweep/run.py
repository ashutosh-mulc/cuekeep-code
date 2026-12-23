"""E021 (gate G22): early image cutoffs, and DSTP's detection score with windows that fit before them.

There are two kinds of condition (one `./ck run E021`, and `sweep` waits for the four generations):
  img-f02 to img-f15  E013's masked condition at earlier fractions: the whole image is hidden from decode step
                      t = floor(lambda x T_ref) on, the prefill is untouched, and the problems, prompts and
                      settings are the same. E013's run.py does the work, unchanged.
  sweep               CPU, no model. For each problem and lambda (these four, and E013's 0.25, 0.5 and 0.75), the
                      masked trace and E013's unmasked rerun at the same t, each summarised over [t - W, t) and
                      [t, t + W) for every W in `sweep.windows` that fits, and for W_max = min(w_cap, t). Also
                      whether each trace's answer flipped (E013's "changed"), for every lambda including E013's
                      0. Every comparison stays within one trace (Q26), as in E014.
Writes (small, `./ck report E021` brings them back): results.jsonl (one row per unit), answers.jsonl (one row per
trace) and run_config.json (settings, and the SHA-256 of every file read, Q24)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from cuekeep.eval.gate_analysis import load_rows
from cuekeep.conditions.runner import source_run_dir
from cuekeep.eval.step_signals import window_mean
from cuekeep.tracking import REPO_ROOT
from cuekeep.tracking.config import display_path
from cuekeep.tracking.records import append_jsonl, read_jsonl
from cuekeep.tracking.run import _git


def experiment_module(folder: str):
    """Another experiment's run.py, loaded by path (E013's generation, E014's step-log reader), unchanged."""
    path = REPO_ROOT / "experiments" / folder / "run.py"
    spec = importlib.util.spec_from_file_location(f"_run_{folder.split('-')[0].lower()}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def r6(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(v, 6)


def unit_windows(sm: Dict[str, Any], sn: Dict[str, Any], Tm: int, Tn: int, t: int, windows: List[int],
                 w_cap: int) -> Dict[str, Any]:
    """For each window W (and "max" = min(w_cap, t)): either why it does not fit, or for each signal in both traces the
    list [masked before, masked after, unmasked before, unmasked after] of means over [t - W, t) and [t, t + W)."""
    out: Dict[str, Any] = {}
    for key, W in [*((str(w), int(w)) for w in windows), ("max", min(int(w_cap), t))]:
        why = ("mask_at_step_0" if t == 0 else "mask_too_early" if t < W or W < 1 else
               "masked_trace_too_short" if Tm < t + W else "unmasked_trace_too_short" if Tn < t + W else None)
        if why:
            out[key] = {"W": W, "why": why}
            continue
        sig = {}
        for s in sm:
            if s in sn:
                a, b = sm[s][:Tm], sn[s][:Tn]
                sig[s] = [r6(window_mean(a, t - W, t)), r6(window_mean(a, t, t + W)),
                          r6(window_mean(b, t - W, t)), r6(window_mean(b, t, t + W))]
        out[key] = {"W": W, "why": None, "signals": sig}
    return out


def sweep(cfg: dict, run) -> dict:
    """Summarise the signals around every cutoff for every window size, and note which answers flipped."""
    e14 = experiment_module("E014-dstp-detector-under-image-removal")
    sw = cfg["sweep"]
    sigs = list(sw["signals"])
    windows = [int(w) for w in sw["windows"]]
    w_cap = int(sw.get("w_cap", 128))
    tol = float(cfg.get("numeric_rel_tol", 0.01))
    out_dir = Path(run.dir)
    close_id = e14.think_close_id(cfg["model"]["id"])

    def folder(name: str) -> Path:
        return source_run_dir(name, cfg, out_dir)

    null_dir = folder(sw["unmasked"])
    null = e14.Condition(null_dir.parent, null_dir.name, sigs, close_id)
    files: Dict[str, Dict[str, str]] = {str(display_path(null_dir)): null.files}
    masked = {float(k): v for k, v in sw["masked"].items()}
    answers_only = {float(k): v for k, v in (sw.get("answers_only") or {}).items()}
    settings = {"windows": windows, "w_cap": w_cap, "signals": sigs, "unmasked": str(display_path(null_dir)),
                "think_close_known": close_id is not None}
    rc = {"condition": {"name": cfg["condition"], "kind": "step_sweep"}, "experiment": out_dir.parent.name,
          "settings": settings, "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
          "files": files}

    answers: List[Dict[str, Any]] = [{"frac": None, "condition": "unmasked", "id": i, "T": null.T(i), "t": None,
                                      "hit_cap": r["hit_cap"], "changed": e14.changed(r, tol)}
                                     for i, r in null.rows.items()]
    done = {r["unit"] for r in read_jsonl(out_dir / "results.jsonl")[0]}
    n_units = usable = 0
    for lam, name in sorted({**answers_only, **masked}.items()):
        d = folder(name)
        if lam in answers_only:                                   # answers only: no window before t = 0
            e14.require_finished(d, "E021 reads its answers")
            rows = {r["id"]: r for r in load_rows(d)}
            answers += [{"frac": lam, "condition": str(display_path(d)), "id": i, "T": int(r["output_tokens"]),
                         "t": r.get("mask_from_step"), "hit_cap": r["hit_cap"], "changed": e14.changed(r, tol)}
                        for i, r in rows.items()]
            files[str(display_path(d))] = {"results.jsonl": e14.sha256(d / "results.jsonl")}
            continue
        c = e14.Condition(d.parent, d.name, sigs, close_id)
        files[str(display_path(d))] = c.files
        for i, r in c.rows.items():
            t = int(r["mask_from_step"])
            answers.append({"frac": lam, "condition": str(display_path(d)), "id": i, "T": c.T(i), "t": t,
                            "hit_cap": r["hit_cap"], "changed": e14.changed(r, tol)})
            n_units += 1
            unit = f"{i}@{lam:g}"
            if unit in done:
                continue
            row = {"unit": unit, "id": i, "frac": lam, "condition": str(display_path(d)), "t": t,
                   "T_mask": c.T(i), "T_null": null.T(i) if i in null.rows else None,
                   "steps_len_mask": c.steps_len(i), "steps_len_null": null.steps_len(i),
                   "think_end_mask": c.think_end.get(i), "think_end_null": null.think_end.get(i),
                   "hit_cap_mask": r["hit_cap"], "changed_mask": e14.changed(r, tol),
                   "changed_null": e14.changed(null.rows[i], tol) if i in null.rows else None, **settings}
            if i not in c.sig or i not in null.sig or i not in null.rows:
                row.update(why="no_step_log_or_unmasked_trace", windows={})
            elif c.T(i) <= t:
                row.update(why="mask_never_fired", windows={})
            else:
                Tm = min(c.T(i), c.steps_len(i) or 0)
                Tn = min(null.T(i), null.steps_len(i) or 0)
                row.update(why=None, windows=unit_windows(c.sig[i], null.sig[i], Tm, Tn, t, windows, w_cap))
                usable += any(w.get("why") is None for w in row["windows"].values())
            append_jsonl(out_dir / "results.jsonl", row)
        del c
    tmp = out_dir / "answers.jsonl.tmp"
    tmp.write_text("".join(json.dumps(a) + "\n" for a in answers))
    tmp.replace(out_dir / "answers.jsonl")
    (out_dir / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))
    print(f"[E021] sweep: {n_units} units ({usable} new ones with at least one window), {len(answers)} traces' answers",
          flush=True)
    return {"n": n_units, "units_with_a_window_new": usable, "traces": len(answers)}


def main(cfg: dict, run) -> dict:
    kind = ((cfg.get("conditions") or {}).get(cfg.get("condition")) or {}).get("kind")
    if kind == "step_sweep":
        return sweep(cfg, run)
    if kind != "region_mask":
        raise ValueError(f"E021 runs region_mask generations and the step_sweep, got {kind!r}")
    return experiment_module("E013-mathverse-image-cutoff-timing").main(cfg, run)
