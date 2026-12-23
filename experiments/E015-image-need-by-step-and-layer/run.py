"""E015 (gate G16): when and where the thinking model needs the image, and where DSTP's repair comes from.

Teacher forced passes over E013's unmasked traces (`full`, Vision Dominant), on the GPU. Nothing is generated.
Every pass reads the same trace, so a masked pass differs from the unmasked one only by the mask (no divergence
between runs, Q26). For each decode step, KL(p_unmasked, p_masked) and the change in the log probability of the
trace's own token (analysis/teacher_forced.py) are summarised for each pass (eval/tf_measures.py).

Two conditions, one folder each (each resumes problem by problem, with one row per problem in results.jsonl):
  map    the image is hidden from decode step t on (t on a fixed grid, or from the first answer token), in one
         set of layers (all, thirds, the top half, the top sixth). Also a second unmasked pass (determinism) and
         a null pass that hides nothing through the masked kernel path (round off floor).
  dstp   FastV (keep 1/3), DSTP (FastV and trigger, tau 0.75, L 20, as in G11) replayed on the trace, DSTP with
         only its early or only its late windows, DSTP's number of windows at random steps (5 seeds), FastV at
         DSTP's own budget on that problem, and the schedule "whole image until step N, FastV's set after" for
         each N in `schedule`.
Also written: profiles.jsonl.gz, the KL of each step for selected passes in bins of 32 steps (stays on the
server).

Sources (on the machine where E013 ran): runs/E013-.../full holds results.jsonl, tokens.jsonl.gz (token ids)
and run_config.json, which leads to G11's run and dataset settings, so the problems and prompts are exactly
E013's."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from cuekeep.analysis.teacher_forced import (argmax_agreement, compare, final_hidden, layer_set, tf_kwargs,
                                             think_end_of)
from cuekeep.conditions.masking import FastV, NullMask, RegionMask, TeacherForcedDSTP
from cuekeep.conditions.runner import model_revision, require_finished, think_close_id
from cuekeep.data.mathverse import load_mathverse
from cuekeep.eval.tf_measures import binned, means_from, summarise_pass
from cuekeep.tracking.config import display_path, resolve_path
from cuekeep.tracking.records import append_jsonl, append_jsonl_gz, read_jsonl, read_jsonl_gz
from cuekeep.tracking.run import _git

KINDS = ("tf_map", "tf_dstp")
GZ_HELP = ("E015 replays E013's unmasked traces from their token ids, which stay where E013 ran. Run `./ck run E015` "
           "on the GPU machine whose checkout holds {src}/ with tokens.jsonl.gz and run_config.json (where E013 ran), "
           "or copy that whole folder there.")


# ----------------------------------------------------------------------------- inputs

def load_source(cfg: dict) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """E013's `full` traces with their problems: [{id, item, tokens, T, hit_cap}], and provenance info."""
    src = resolve_path(cfg["source"])
    require_finished(src, "E015 replays E013's finished unmasked rerun")
    tok_file = src / "tokens.jsonl.gz"
    if not tok_file.exists():
        raise FileNotFoundError(f"{display_path(tok_file)} is missing. " + GZ_HELP.format(src=display_path(src)))
    if not (src / "run_config.json").exists():
        raise FileNotFoundError(f"{display_path(src / 'run_config.json')} is missing (a partial copy of E013's runs?). "
                                + GZ_HELP.format(src=display_path(src)))
    rc = json.loads((src / "run_config.json").read_text())
    if rc["condition"]["kind"] != "full":
        raise ValueError(f"source must be E013's unmasked condition, got {rc['condition']['name']}")
    e13 = rc["config"]
    arm = rc["condition"].get("arm", "vd")
    g11 = beside(src, e13["source_runs"][arm])
    items = {it["id"]: it for it in load_mathverse(json.loads((g11 / "run_config.json").read_text())["config"]["dataset"])}
    rows = read_jsonl(src / "results.jsonl")[0]
    toks, clean = read_jsonl_gz(tok_file)
    if not clean:
        print(f"[E015] {display_path(tok_file)} ends in a broken record; {len(toks)} read", flush=True)
    tokens = {d["id"]: d["tokens"] for d in toks}
    out = []
    for r in rows:
        if r["id"] not in items:
            raise ValueError(f"{r['id']} is in {display_path(src)} but not in G11's dataset settings")
        out.append({"id": r["id"], "item": items[r["id"]], "tokens": tokens.get(r["id"]),
                    "T": int(r["output_tokens"]), "hit_cap": bool(r["hit_cap"])})
    info = {"source": str(display_path(src)), "arm": arm, "g11_run": str(display_path(g11)), "n_traces": len(out),
            "files": {f.name: _sha256(f) for f in (tok_file, src / "results.jsonl")}}
    return out, info


def beside(src: Path, p: str) -> Path:
    """A `runs/...` path recorded in E013's config, under the runs folder that holds `src` (E013's condition folder),
    not under the current one: `./ck smoke` runs with its own runs folder but reads E013's real runs."""
    q = Path(p)
    if q.parts and q.parts[0] == "runs" and not q.is_absolute():
        return src.parent.parent.joinpath(*q.parts[1:])
    return resolve_path(p)


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- passes

def map_passes(cfg: dict, n_layers: int, T: int, think_end: Optional[int], finished: bool) -> List[Dict[str, Any]]:
    """The map condition's passes for one trace: (name, t, layer set) for every grid cell that fits, plus the
    determinism and round-off controls. t = 'answer' is the first answer step (finished traces only)."""
    sets = {name: layer_set(fr, n_layers) for name, fr in cfg["layer_sets"].items()}
    out = [{"name": "unmasked-again", "kind": "none", "t": 0},
           {"name": "null", "kind": "null", "t": 0}]
    times: List[Tuple[str, int]] = [(str(t), int(t)) for t in cfg["times"] if int(t) < T]
    if finished and think_end is not None and think_end + 1 < T:
        times.append(("answer", think_end + 1))
    for tname, t in times:
        for lname, layers in sets.items():
            out.append({"name": f"img@{tname}/{lname}", "kind": "image", "t": t, "t_name": tname,
                        "layers": lname, "layer_ids": layers})
    return out


def dstp_passes(cfg: dict) -> List[Dict[str, Any]]:
    """The dstp condition's passes (fastv-matched is added after `dstp`, from its measured budget)."""
    d = cfg["dstp"]
    out = [{"name": "fastv33", "kind": "fastv"},
           {"name": "dstp", "kind": "dstp", "windows": "all"},
           {"name": "dstp-early", "kind": "dstp", "windows": "early"},
           {"name": "dstp-late", "kind": "dstp", "windows": "late"}]
    out += [{"name": f"dstp-random{k}", "kind": "dstp", "windows": "random", "seed": k} for k in range(int(d["random_seeds"]))]
    out += [{"name": f"sched{n}", "kind": "sched", "from_step": int(n)} for n in cfg["schedule"]]
    return out


def policy_for(p: Dict[str, Any], cfg: dict, span, P: int, seed_base: int, vis_dstp: Optional[float] = None):
    """The masking policy of one pass, or None for the unmasked pass."""
    vis = (span.start, span.end)
    d = cfg["dstp"]
    if p["kind"] == "none":
        return None
    if p["kind"] == "null":
        return NullMask(vis, P, 0)
    if p["kind"] == "image":
        return RegionMask(vis, P, range(span.start, span.end), p["t"], layers=p["layer_ids"])
    if p["kind"] == "fastv":
        return FastV(vis, P, d["keep_ratio"], d["k_layer"])
    if p["kind"] == "fastv_matched":
        return FastV(vis, P, vis_dstp, d["k_layer"])
    if p["kind"] == "sched":
        return FastV(vis, P, d["keep_ratio"], d["k_layer"], from_step=p["from_step"])
    if p["kind"] == "dstp":
        return TeacherForcedDSTP(vis, P, d["keep_ratio"], d["k_layer"], d["tau"], d["window"],
                                 windows=p["windows"], split=int(d["split"]), seed=seed_base * 1000 + p.get("seed", 0),
                                 reselect=d.get("reselect", "per_set"),
                                 apply_from=d.get("apply_from", "next"))
    raise ValueError(f"unknown pass kind {p['kind']!r}")


def run_problem(adapter, cfg: dict, kind: str, tr: Dict[str, Any], close_id: Optional[int],
                seed_base: int, profile_names: Tuple[str, ...]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run every pass of one condition on one trace and return the results row and the profiles row."""
    item, ids = tr["item"], list(tr["tokens"])
    T = len(ids)
    inputs = adapter.build_inputs(item["image"], item["question"], item.get("system"))
    spans = adapter.visual_spans(inputs)
    if len(spans) != 1:
        raise ValueError(f"{tr['id']}: expected one image, got {len(spans)} visual spans")
    span = spans[0]
    P = int(inputs["input_ids"].shape[1])
    kw = tf_kwargs(inputs, ids)
    model, head = adapter.model, adapter.model.lm_head
    n_layers = int(model.config.text_config.num_hidden_layers)
    think_end = think_end_of(ids, close_id)
    finished = not tr["hit_cap"]
    t0 = time.perf_counter()
    h_ref = final_hidden(model, kw, P, T)
    agree = argmax_agreement(head, h_ref, ids)
    passes = map_passes(cfg, n_layers, T, think_end, finished) if kind == "tf_map" else dstp_passes(cfg)
    rows, prof = [], {}
    vis_dstp = None
    k = 0
    while k < len(passes):
        p = passes[k]
        pol = policy_for(p, cfg, span, P, seed_base, vis_dstp)
        h = final_hidden(model, kw, P, T, pol)
        kl, dlp = compare(head, h_ref, h, ids)
        row = {"pass": p["name"], "t": p.get("t", 0), **{x: p[x] for x in ("t_name", "layers") if x in p},
               **summarise_pass(kl.numpy(), dlp.numpy(), think_end, finished, t=int(p.get("t", 0)),
                                local=int(cfg["local_window"]))}
        if kind == "tf_map" and (p["kind"] == "null" or (p["kind"] == "image" and p["t"] == 0)):
            row["kl_from"] = means_from(kl.numpy(), cfg["times"], think_end)
        if pol is not None:
            s = pol.summary()
            row["vis"] = round(float(s["visible_visual_frac"]), 5)
            for key in ("dstp_triggers", "windows_applied"):
                if key in s:
                    row[key] = s[key]
        rows.append(row)
        if p["name"] in profile_names or (p["name"].startswith("img@") and p["name"].endswith("/all")):
            prof[p["name"]] = binned(kl.numpy(), int(cfg["profile_bin"]))
        if p["name"] == "dstp":                       # FastV at this problem's DSTP budget, right after DSTP
            vis_dstp = min(1.0, max(float(row["vis"]), 1.0 / span.num_tokens))
            passes.insert(k + 1, {"name": "fastv-matched", "kind": "fastv_matched"})
        k += 1
    secs = time.perf_counter() - t0
    res = {"id": tr["id"], "condition": kind_name(kind), "eligible": True, "why": None, "T": T, "P": P, "n_vis": span.num_tokens,
           "think_end": think_end, "finished": finished, "hit_cap": tr["hit_cap"], "argmax_agreement": round(agree, 5),
           "n_layers": n_layers, "seconds": round(secs, 2), "settings": settings_of(cfg, kind), "passes": rows}
    return res, {"id": tr["id"], "bin": int(cfg["profile_bin"]), "profiles": prof}


def settings_of(cfg: dict, kind: str) -> Dict[str, Any]:
    """The settings the analysis needs, stored on every row so that it never reads them twice from two places."""
    if kind == "tf_map":
        return {"times": [int(t) for t in cfg["times"]], "layer_sets": list(cfg["layer_sets"]),
                "local_window": int(cfg["local_window"])}
    d = cfg["dstp"]
    return {"keep_ratio": d["keep_ratio"], "k_layer": d["k_layer"], "tau": d["tau"], "window": d["window"],
            "split": int(d["split"]), "random_seeds": int(d["random_seeds"]), "reselect": d.get("reselect", "per_set"),
            "apply_from": d.get("apply_from", "next"),
            "schedule": [int(n) for n in cfg["schedule"]]}


def kind_name(kind: str) -> str:
    return {"tf_map": "map", "tf_dstp": "dstp"}[kind]


def why_not(tr: Dict[str, Any], min_steps: int) -> Optional[str]:
    """Why a trace cannot be used, or None when it can."""
    if tr["tokens"] is None:
        return "no_token_ids"
    if len(tr["tokens"]) != tr["T"]:
        return "token_count_mismatch"
    if tr["T"] < min_steps:
        return "trace_too_short"
    return None


# ----------------------------------------------------------------------------- main

def main(cfg: dict, run) -> dict:
    """Run every pass of one condition on every usable trace."""
    from cuekeep.models import get_adapter

    name = cfg["condition"]
    spec = dict((cfg.get("conditions") or {})[name])
    if spec.get("kind") not in KINDS:
        raise ValueError(f"condition {name}: kind must be one of {KINDS}, got {spec.get('kind')!r}")
    out_dir = Path(run.dir)
    traces, info = load_source(cfg)
    if cfg.get("item_limit"):
        traces = traces[:int(cfg["item_limit"])]
    print(f"[E015] {name}: {len(traces)} traces from {info['source']} (arm {info['arm']})", flush=True)
    print(f"[E015] loading {cfg['model']['id']} ...", flush=True)
    adapter = get_adapter(cfg["model"], cfg["device"]).load()
    close_id = think_close_id(adapter)
    rc = {"condition": {**spec, "name": name}, "experiment": out_dir.parent.name, "run_dir": str(out_dir),
          "n_items": len(traces), "model_id": adapter.model_id, "model_revision": model_revision(adapter),
          "dtype": adapter.cfg.get("dtype"), "attn_implementation": adapter.cfg.get("attn_implementation", "sdpa"),
          "torch": torch.__version__, "git_commit": _git("rev-parse", "HEAD"),
          "git_dirty": bool(_git("status", "--porcelain")), "think_close_id": close_id, "source": info,
          "config": cfg}
    try:
        import transformers
        rc["transformers"] = transformers.__version__
    except Exception:
        pass
    if not (out_dir / "run_config.json").exists():
        (out_dir / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))
    res_file = out_dir / "results.jsonl"
    done = {r["id"] for r in read_jsonl(res_file)[0]} if res_file.exists() else set()
    todo = [(j, tr) for j, tr in enumerate(traces) if tr["id"] not in done]
    print(f"[E015] {name}: {len(done)} done earlier, {len(todo)} to run", flush=True)
    profile_names = tuple(cfg.get("profile_passes") or ())
    t_start = time.time()
    for k, (j, tr) in enumerate(todo, 1):
        why = why_not(tr, int(cfg.get("min_steps", 2)))
        if why:
            append_jsonl(res_file, {"id": tr["id"], "condition": name, "eligible": False, "why": why, "T": tr["T"]})
            continue
        row, prof = run_problem(adapter, cfg, spec["kind"], tr, close_id, j, profile_names)
        append_jsonl_gz(out_dir / "profiles.jsonl.gz", prof)        # before the row: a resumed run redoes both
        append_jsonl(res_file, row)
        el = time.time() - t_start
        print(f"[E015] {name} {k}/{len(todo)} {tr['id']}: T {row['T']}, {len(row['passes'])} passes, "
              f"{row['seconds']:.1f} s (elapsed {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left)",
              flush=True)
    rows = read_jsonl(res_file)[0]
    used = [r for r in rows if r.get("eligible")]
    return {"condition": name, "n": len(rows), "n_eligible": len(used),
            "seconds_mean": (sum(r["seconds"] for r in used) / len(used)) if used else None,
            "argmax_agreement_mean": (sum(r["argmax_agreement"] for r in used) / len(used)) if used else None}
