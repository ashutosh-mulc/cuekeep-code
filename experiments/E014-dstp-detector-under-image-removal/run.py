"""E014 (gate G15): summarise E013's logs of each step around every mask step. No model, CPU only, minutes.

Reads E013's condition folders (config `source`), on the machine where E013 ran:
  results.jsonl     per trace: mask step t, length and answers (small, also on the laptop)
  steps.jsonl.gz    per decode step: DSTP's RVIS score, the attention mass on the image at layers 1, 18 and 35,
                    and the next token entropy (too large to send back, so it is summarised here)
  tokens.jsonl.gz   generated token ids, to find </think> (for the subset of thinking steps only)
Writes into this run folder (all small, so `./ck report E014` brings them back):
  results.jsonl     one row per unit (problem and mask fraction): the masked trace and the unmasked rerun
                    (`full`) at the same step t, each summarised over [t - W, t) and [t, t + W), with DSTP's
                    simulated trigger and a profile around t. Units whose windows do not fit are written too
                    (eligible false, with the reason).
  traces.jsonl      one row per E013 trace: signal levels and DSTP's simulated trigger rate (selectivity).
  run_config.json   settings, and the SHA-256 of each source file, so the analysed logs are pinned (Q24).

Every comparison stays within one trace. E013's conditions split from each other before their mask steps (Q26),
so a masked trace is compared with itself before t, and with the change that the unmasked rerun shows at t."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from cuekeep.eval.gate_analysis import load_rows
from cuekeep.conditions.runner import require_finished
from cuekeep.eval.gate_analysis import same_answer
from cuekeep.eval.step_signals import signals_of, trace_summary, window_stats
from cuekeep.tracking.config import display_path, resolve_path
from cuekeep.tracking.records import append_jsonl, read_jsonl, read_jsonl_gz
from cuekeep.tracking.run import _git

GZ_HELP = ("E014 summarises E013's per-step logs, which stay where E013 ran. Run `./ck run E014` in the checkout "
           "that holds runs/{exp}/<condition>/ with their .gz files (the job host), or copy whole condition folders.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def think_close_id(model_id: str) -> Optional[int]:
    """The id of </think> from the model's tokenizer (Hugging Face cache), or None if it cannot be loaded."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
        i = tok.convert_tokens_to_ids("</think>")
        return None if i is None or i == tok.unk_token_id else int(i)
    except Exception as e:                                     # no cache and no network: skip the thinking subset
        print(f"[E014] no tokenizer for {model_id} ({type(e).__name__}); the thinking-only subset is skipped", flush=True)
        return None


class Condition:
    """One E013 condition folder: its rows, per-trace signals and where each trace's thinking ends."""

    def __init__(self, src: Path, name: str, signals: List[str], close_id: Optional[int]):
        """Read one of E013's condition folders: rows, step logs and where </think> is."""
        self.name, self.dir = name, src / name
        require_finished(self.dir, f"E014 reads E013's finished {name} run")
        steps = self.dir / "steps.jsonl.gz"
        if not steps.exists():
            raise FileNotFoundError(f"{display_path(steps)} is missing. " + GZ_HELP.format(exp=src.name))
        self.rows = {r["id"]: r for r in load_rows(self.dir)}
        recs, clean = read_jsonl_gz(steps)
        if not clean:
            print(f"[E014] {display_path(steps)} ends in a broken record; {len(recs)} records read", flush=True)
        self.sig = {r["id"]: signals_of(r, signals) for r in recs}
        self.think_end: Dict[str, Optional[int]] = {}
        tok_file = self.dir / "tokens.jsonl.gz"
        if close_id is not None and tok_file.exists():
            for r in read_jsonl_gz(tok_file)[0]:
                ids = r["tokens"]
                self.think_end[r["id"]] = ids.index(close_id) if close_id in ids else None
        self.files = {f.name: sha256(f) for f in (steps, tok_file, self.dir / "results.jsonl") if f.exists()}

    def T(self, i: str) -> int:
        return int(self.rows[i]["output_tokens"])

    def steps_len(self, i: str) -> Optional[int]:
        s = self.sig.get(i)
        return min(len(v) for v in s.values()) if s else None


def split_of(row: Dict[str, Any], T: int) -> Optional[int]:
    """The mask step, if the mask fired after step 0 (levels are then also given before and after it)."""
    t = row.get("mask_from_step")
    return int(t) if t and t < T else None


def changed(row: Dict[str, Any], tol: float) -> bool:
    """G14's "answer changed": differs from G11's full answer, or hit the cap."""
    return bool(row["hit_cap"]) or not same_answer(row.get("extracted_answer"), row.get("ref_answer"), tol)


def main(cfg: dict, run) -> dict:
    """Summarise the step logs around each mask step and write the rows that the analysis reads."""
    src = resolve_path(cfg["source"])
    sigs = list(cfg["signals"])
    rvis = [s for s in sigs if s.startswith("rvis_cos/")]
    W = int(cfg["window"])
    tau, L = float(cfg["dstp"]["tau"]), int(cfg["dstp"]["window"])
    span, bin_ = int(cfg["profile"]["span"]), int(cfg["profile"]["bin"])
    tol = float(cfg.get("numeric_rel_tol", 0.01))
    masked = {float(f): c for f, c in cfg["masked"].items()}
    close_id = think_close_id(cfg["model"]["id"])
    settings = {"window": W, "tau": tau, "dstp_window": L, "profile_span": span, "profile_bin": bin_,
                "null_condition": cfg["unmasked"], "think_close_known": close_id is not None}

    null = Condition(src, cfg["unmasked"], sigs, close_id)
    plan = {f: read_jsonl(src / c / "results.jsonl")[0] for f, c in masked.items()}
    n_units = sum(len(v) for v in plan.values())
    out_dir = Path(run.dir)
    done = {r["unit"] for r in read_jsonl(out_dir / "results.jsonl")[0]}
    files: Dict[str, Dict[str, str]] = {null.name: null.files}
    rc = {"condition": {"name": cfg["condition"], "kind": "step_summary"}, "experiment": out_dir.parent.name,
          "n_items": n_units, "source": str(display_path(src)), "settings": settings, "signals": sigs,
          "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")), "files": files}
    (out_dir / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))     # rewritten at the end
    print(f"[E014] {n_units} units from {display_path(src)} ({', '.join(masked.values())} against {null.name}); "
          f"{len(done)} done earlier", flush=True)

    traces: List[Dict[str, Any]] = []

    def trace_row(c: Condition, i: str) -> Dict[str, Any]:
        r = c.rows[i]
        split = split_of(r, c.T(i))
        sig = c.sig.get(i, {})
        return {"condition": c.name, "id": i, "arm": r.get("arm"), "T": c.T(i), "steps_len": c.steps_len(i),
                "hit_cap": r["hit_cap"], "mask_from_step": r.get("mask_from_step"), "think_end": c.think_end.get(i),
                "changed": changed(r, tol), **trace_summary(sig, c.T(i), tau, L, rvis, split)}

    traces += [trace_row(null, i) for i in null.rows]
    eligible = 0
    for f, cname in masked.items():
        c = Condition(src, cname, sigs, close_id)
        files[cname] = c.files
        for i, r in c.rows.items():
            t = int(r["mask_from_step"])
            traces.append(trace_row(c, i))
            unit = f"{i}@{f:g}"
            Tm = min(c.T(i), c.steps_len(i) or 0)
            Tn = min(null.T(i), null.steps_len(i) or 0) if i in null.rows else 0
            why = ("no_step_log" if i not in c.sig or i not in null.sig else
                   "mask_never_fired" if c.T(i) <= t else
                   "mask_too_early" if t < W else
                   "masked_trace_too_short" if Tm < t + W else
                   "unmasked_trace_too_short" if Tn < t + W else None)
            eligible += why is None
            if unit in done:
                continue
            row = {"unit": unit, "id": i, "frac": f, "condition": cname, "t": t, "eligible": why is None, "why": why,
                   **settings, "T_mask": c.T(i), "T_null": null.T(i) if i in null.rows else None,
                   "steps_len_mask": c.steps_len(i), "steps_len_null": null.steps_len(i),
                   "think_end_mask": c.think_end.get(i), "think_end_null": null.think_end.get(i),
                   "hit_cap_mask": r["hit_cap"], "hit_cap_null": null.rows[i]["hit_cap"] if i in null.rows else None,
                   "changed_mask": changed(r, tol), "changed_null": changed(null.rows[i], tol) if i in null.rows else None,
                   "signals": {}}
            if why is None:
                sm = window_stats(c.sig[i], Tm, t, W, tau, L, rvis, span, bin_)
                sn = window_stats(null.sig[i], Tn, t, W, tau, L, rvis, span, bin_)
                row["signals"] = {s: {"mask": sm[s], "null": sn[s]} for s in sm if s in sn}
            append_jsonl(out_dir / "results.jsonl", row)
        del c
    for cname in cfg.get("also_summarise") or []:
        if not (src / cname).exists():
            print(f"[E014] {cname}: not in {display_path(src)}; left out of the selectivity table", flush=True)
            continue
        c = Condition(src, cname, sigs, close_id)
        files[cname] = c.files
        traces += [trace_row(c, i) for i in c.rows]
    tmp = out_dir / "traces.jsonl.tmp"
    tmp.write_text("".join(json.dumps(t) + "\n" for t in traces))
    tmp.replace(out_dir / "traces.jsonl")
    (out_dir / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))
    missing = sorted({s for t in traces for s in sigs} - {s for t in traces for s in t["levels"]})
    if missing:
        print(f"[E014] signals not in the step logs: {', '.join(missing)}", flush=True)
    print(f"[E014] {eligible} of {n_units} units usable; {len(traces)} traces summarised", flush=True)
    return {"n": n_units, "eligible_units": eligible, "traces": len(traces), "signals_missing": missing}
