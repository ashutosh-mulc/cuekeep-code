"""Gate analyses of the "where vs what" experiments (E016–E020, gates G17–G21; research/where_vs_what_design.md).

Conditions are named `<model>-<dataset>-<method>`: model t (Qwen3-VL-4B-Thinking) or i (Instruct); dataset
refcoco (W1), countbench (W2), textvqa (R1), chartqa (R2); method full, blank, random, fastv, divprune,
downsample, dstp, fastv-matched. A gate reads its own experiment's runs and, for the conditions it does not run
again (Full, and FastV after G18), the finished runs of the earlier experiments listed in `gate.baseline_runs`.

Every comparison is paired by item: the difference of mean scores in points (100 × the 0–1 metric), a percentile
bootstrap 95 % CI over items, and an exact two-sided sign test on the items whose scores differ (the exact
McNemar test when the scores are 0/1). p-values are Holm-adjusted within each gate. The decision rules use the
point estimates, as pre-registered; the CIs and adjusted p-values are reported beside them.
"""
from __future__ import annotations

from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .gate_stats import mcnemar_exact, paired_diff

Rows = List[Dict[str, Any]]
CELL = {"refcoco": "W1", "countbench": "W2", "textvqa": "R1", "chartqa": "R2"}
DATASETS = ("refcoco", "textvqa", "countbench", "chartqa")


# ----------------------------------------------------------------------------- reading runs

def run_finished(d: Path) -> bool:
    from ..tracking.run import read_json
    return (read_json(Path(d) / "meta.json") or {}).get("status") == "ok"


def with_baselines(runs: Dict[str, Rows], g: Dict[str, Any], needed: Sequence[str]) -> Tuple[Dict[str, Rows], List[str]]:
    """This experiment's runs plus the needed conditions found finished in `g['baseline_runs']` folders."""
    from ..tracking import resolve_path
    from .gate_analysis import load_rows
    out = dict(runs)
    for c in needed:
        if c in out:
            continue
        for base in g.get("baseline_runs") or []:
            d = resolve_path(base) / c
            if (d / "results.jsonl").exists() and run_finished(d):
                out[c] = load_rows(d)
                break
    return out, [c for c in needed if c not in out]


def score(r: Dict[str, Any]) -> float:
    return float(r["score"]) if r.get("score") is not None else float(bool(r.get("correct")))


def holm(p: Dict[str, float]) -> Dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(p, key=lambda k: p[k])
    m, run, adj = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


def compare(runs: Dict[str, Rows], a: str, b: str, n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """a − b on the items both ran, in points."""
    A, B = {r["id"]: r for r in runs[a]}, {r["id"]: r for r in runs[b]}
    ids = sorted(set(A) & set(B))
    x, y = [score(A[i]) for i in ids], [score(B[i]) for i in ids]
    pd = paired_diff(x, y, n_boot=n_boot, seed=seed)
    up, down = sum(1 for u, v in zip(x, y) if u > v), sum(1 for u, v in zip(x, y) if u < v)
    return {"a": a, "b": b, "n": len(ids), "acc_a": 100 * mean(x) if x else float("nan"),
            "acc_b": 100 * mean(y) if y else float("nan"), "diff": 100 * pd["diff"], "lo": 100 * pd["lo"],
            "hi": 100 * pd["hi"], "a_better": up, "b_better": down, "p": mcnemar_exact(up, down)}


def contrast(runs: Dict[str, Rows], pairs: Sequence[Tuple[str, str]], signs: Sequence[float],
             n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Σ sign · (a − b) over paired comparisons on different item sets, each resampled on its own items."""
    import numpy as np
    rng = np.random.default_rng(seed)
    total, boots = 0.0, np.zeros(n_boot)
    for (a, b), s in zip(pairs, signs):
        A, B = {r["id"]: r for r in runs[a]}, {r["id"]: r for r in runs[b]}
        ids = sorted(set(A) & set(B))
        d = np.array([score(A[i]) - score(B[i]) for i in ids])
        total += s * d.mean()
        boots += s * d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"value": 100 * float(total), "lo": 100 * float(lo), "hi": 100 * float(hi)}


def item_contrast(runs: Dict[str, Rows], a1: str, b1: str, a2: str, b2: str, n_boot: int = 10000,
                  seed: int = 0) -> Dict[str, float]:
    """(a1 − b1) − (a2 − b2) per item on the items all four ran (two models on the same items)."""
    R = [{r["id"]: r for r in runs[c]} for c in (a1, b1, a2, b2)]
    ids = sorted(set.intersection(*(set(x) for x in R)))
    x = [score(R[0][i]) - score(R[1][i]) for i in ids]
    y = [score(R[2][i]) - score(R[3][i]) for i in ids]
    pd = paired_diff(x, y, n_boot=n_boot, seed=seed)
    return {"n": len(ids), "value": 100 * pd["diff"], "lo": 100 * pd["lo"], "hi": 100 * pd["hi"]}


def trace_stats(rows: Rows) -> Dict[str, Any]:
    n = len(rows)
    toks = [r["output_tokens"] for r in rows]
    return {"n": n, "score": 100 * mean(score(r) for r in rows) if n else float("nan"),
            "tokens_mean": mean(toks) if n else float("nan"), "tokens_median": median(toks) if n else float("nan"),
            "hit_cap": mean(bool(r["hit_cap"]) for r in rows) if n else float("nan"),
            "think_closed": mean(bool(r["think_closed"]) for r in rows) if n else float("nan"),
            "parsed": mean(bool(r.get("parsed")) for r in rows) if n else float("nan"),
            "visible": mean(float(r["visible_visual_frac"]) for r in rows) if n else float("nan"),
            "s_per_item": mean(float(r["wall_clock_s"]) for r in rows) if n else float("nan")}


# ----------------------------------------------------------------------------- RefCOCO diagnostics

def box_diagnostics(runs: Dict[str, Rows], cond: str, full: str) -> Dict[str, Any]:
    """`cond`'s boxes against Full's on the same items (0–1000 coordinates): IoU, area ratio, and the signed shift
    of each edge (‰ of the image side; + = right/down), grouped by the vertical third of Full's box centre
    (test 2's "bottom edge lost at every height")."""
    F, C = {r["id"]: r for r in runs[full]}, {r["id"]: r for r in runs[cond]}
    from .wherewhat_scoring import box_iou
    ious, areas = [], []
    shifts: Dict[str, Dict[str, List[float]]] = {t: {e: [] for e in ("left", "top", "right", "bottom")}
                                                 for t in ("top", "middle", "bottom")}
    for i in sorted(set(F) & set(C)):
        bf, bc = F[i].get("box_rel"), C[i].get("box_rel")
        if not bf or not bc:
            continue
        ious.append(box_iou(bc, bf))
        af = (bf[2] - bf[0]) * (bf[3] - bf[1])
        if af > 0:
            areas.append((bc[2] - bc[0]) * (bc[3] - bc[1]) / af)
        cy = (bf[1] + bf[3]) / 2
        third = "top" if cy < 1000 / 3 else ("middle" if cy < 2000 / 3 else "bottom")
        for k, e in enumerate(("left", "top", "right", "bottom")):
            shifts[third][e].append(bc[k] - bf[k])
    return {"n": len(ious), "iou_median": median(ious) if ious else None,
            "area_ratio_median": median(areas) if areas else None,
            "shift_mean": {t: {e: (round(mean(v), 1) if v else None) for e, v in es.items()} | {"n": len(es["top"])}
                           for t, es in shifts.items()}}


def coverage(rows: Rows) -> Dict[str, Any]:
    """Mean share of the GT box's interior and border-ring cells the kept set keeps (RefCOCO)."""
    inner = [r["cover_interior"] for r in rows if r.get("cover_interior") is not None]
    ring = [r["cover_border"] for r in rows if r.get("cover_border") is not None]
    both = [r for r in rows if r.get("cover_interior") is not None and r.get("cover_border") is not None]
    return {"n_ring": len(ring), "n_interior": len(inner), "interior": mean(inner) if inner else None,
            "border": mean(ring) if ring else None,
            "outside": mean(r["cover_outside"] for r in rows if r.get("cover_outside") is not None)
            if any(r.get("cover_outside") is not None for r in rows) else None,
            "interior_gt_border_share": (mean(r["cover_interior"] > r["cover_border"] for r in both) if both else None)}


# ----------------------------------------------------------------------------- formatting

def _f(x: Optional[float], nd: int = 1) -> str:
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _cmp_row(label: str, c: Dict[str, Any], padj: Optional[float]) -> str:
    return (f"| {label} | {c['n']} | {_f(c['acc_a'])} | {_f(c['acc_b'])} | {_f(c['diff'])} [{_f(c['lo'])}, "
            f"{_f(c['hi'])}] | {c['a_better']}/{c['b_better']} | {_f(c['p'], 3)} | {_f(padj, 3)} |")


CMP_HEAD = ["| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |",
            "|---|---|---|---|---|---|---|---|"]


def _stats_table(runs: Dict[str, Rows], conds: Sequence[str]) -> List[str]:
    out = ["| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | "
           "visible visual share | s per item |", "|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        if c not in runs:
            continue
        s = trace_stats(runs[c])
        out.append(f"| {c} | {s['n']} | {_f(s['score'])} | {_f(s['tokens_mean'], 0)} / {_f(s['tokens_median'], 0)} | "
                   f"{_f(100 * s['hit_cap'])} % | {_f(100 * s['think_closed'])} % | {_f(100 * s['parsed'])} % | "
                   f"{_f(s['visible'], 3)} | {_f(s['s_per_item'], 0)} |")
    return out


def _box_lines(runs: Dict[str, Rows], conds: Sequence[str], full: str) -> Tuple[List[str], Dict[str, Any]]:
    out = ["", "RefCOCO boxes against Full's (0–1000 coordinates; edge shifts in ‰ of the image side, + = right/down, "
           "by the vertical third of Full's box centre):", "",
           "| condition | n | median IoU with Full | median area ratio | third | n | left | top | right | bottom |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    summ: Dict[str, Any] = {}
    for c in conds:
        if c not in runs or full not in runs:
            continue
        b = box_diagnostics(runs, c, full)
        summ[c] = b
        for k, t in enumerate(("top", "middle", "bottom")):
            s = b["shift_mean"][t]
            lead = (f"| {c} | {b['n']} | {_f(b['iou_median'], 3)} | {_f(b['area_ratio_median'], 3)} |" if k == 0
                    else "| | | | |")
            out.append(f"{lead} {t} | {s['n']} | {_f(s['left'])} | {_f(s['top'])} | {_f(s['right'])} | {_f(s['bottom'])} |")
    return out, summ


def _coverage_lines(runs: Dict[str, Rows], conds: Sequence[str]) -> Tuple[List[str], Dict[str, Any]]:
    out = ["", "Kept-token map on RefCOCO: mean share of the GT box's cells kept (interior, border ring, outside the "
           "box). Prediction: FastV keeps the interior and drops the border; DivPrune keeps both.", "",
           "| condition | items (ring / interior) | interior | border ring | outside | items with interior > border |",
           "|---|---|---|---|---|---|"]
    summ: Dict[str, Any] = {}
    for c in conds:
        if c not in runs:
            continue
        v = coverage(runs[c])
        summ[c] = v
        out.append(f"| {c} | {v['n_ring']} / {v['n_interior']} | {_f(v['interior'], 3)} | {_f(v['border'], 3)} | "
                   f"{_f(v['outside'], 3)} | {_f(None if v['interior_gt_border_share'] is None else 100 * v['interior_gt_border_share'])} % |")
    return out, summ


def _missing(md_title: str, missing: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    md = (f"## {md_title}\n\nNot computed: these conditions have no finished run here or in `gate.baseline_runs`: "
          f"{', '.join(missing)}.")
    return md, {"gate/pass": None, "gate/verdict": "incomplete", "gate/missing": list(missing)}


# ----------------------------------------------------------------------------- G17 (E016): floor and trace length

def analyze_g17(runs: Dict[str, Rows], g: Dict[str, Any], dirs=None, **_: Any) -> Tuple[str, Dict[str, Any]]:
    floor = float(g["floor_min_pts"])
    models = g.get("models", ["t", "i"])
    needed = [f"{m}-{ds}-{c}" for m in models for ds in DATASETS for c in ("full", "blank")]
    title = "G17: does each task need the image? (Full − No image, and trace lengths)"
    missing = [c for c in needed if c not in runs]
    if missing:
        return _missing(title, missing)
    out: Dict[str, Any] = {}
    p: Dict[str, float] = {}
    cmps = {}
    for m in models:
        for ds in DATASETS:
            c = compare(runs, f"{m}-{ds}-full", f"{m}-{ds}-blank")
            cmps[(m, ds)] = c
            p[f"{m}-{ds}"] = c["p"]
    padj = holm(p)
    keep = {ds: cmps[("t", ds)]["diff"] >= floor for ds in DATASETS}
    for ds in DATASETS:
        out[f"gate/floor_pts/{ds}"] = round(cmps[("t", ds)]["diff"], 1)
        out[f"gate/keep/{ds}"] = keep[ds]
        if "i" in models:
            out[f"gate/floor_pts_instruct/{ds}"] = round(cmps[("i", ds)]["diff"], 1)
    out["gate/kept"] = [ds for ds in DATASETS if keep[ds]]
    stats = {c: trace_stats(runs[c]) for c in needed}
    out["gate/tokens_mean"] = {c: round(s["tokens_mean"], 1) for c, s in stats.items()}
    out["gate/hit_cap"] = {c: round(s["hit_cap"], 3) for c, s in stats.items()}
    # later gates, from the measured seconds per item of Full (each item's wall clock with `jobs` running at once)
    jobs, n = int(g.get("estimate_jobs", 4)), int(g.get("estimate_items", 100))
    sec = {(m, ds): stats[f"{m}-{ds}-full"]["s_per_item"] for m in models for ds in DATASETS}
    plan = {"G18": [("t", "refcoco", 2), ("t", "textvqa", 2)],
            "G19": [("t", "countbench", 2), ("t", "chartqa", 2)] + [("i", ds, 2) for ds in DATASETS if "i" in models],
            "G20": [("t", ds, 2) for ds in DATASETS],
            "G21": [("t", "countbench", 2), ("t", "chartqa", 2)]}
    est = {k: round(sum(sec[(m, ds)] * n * k_ for m, ds, k_ in v) / jobs / 3600, 1) for k, v in plan.items()}
    out["gate/est_hours"] = est
    out["gate/pass"] = keep["refcoco"] and keep["textvqa"]
    out["gate/verdict"] = ("W1 and R1 kept" if out["gate/pass"] else
                           "W1 or R1 below the floor: G18 cannot run as planned (human)")
    md = [f"## {title}", "",
          f"Floor rule (Thinking): keep a dataset only if Full − No image ≥ {floor:g} points. Instruct is reported.", "",
          *CMP_HEAD]
    for (m, ds), c in cmps.items():
        md.append(_cmp_row(f"{m} {CELL[ds]} {ds}: full − blank", c, padj[f"{m}-{ds}"]))
    md += ["", "Kept (Thinking): " + ", ".join(f"{CELL[ds]} {ds} {'yes' if keep[ds] else 'NO'}" for ds in DATASETS)
           + ".", "", *_stats_table(runs, needed), "",
           f"Estimated wall time of the later gates ({n} items, {jobs} conditions at a time, from Full's seconds per "
           "item; pruned conditions can run longer or shorter): " + ", ".join(f"{k} {v} h" for k, v in est.items()) + ".",
           "", f"**G17 {'PASSES' if out['gate/pass'] else 'FAILS'}**: {out['gate/verdict']}."]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G18 (E017): H1

def analyze_g18(runs: Dict[str, Rows], g: Dict[str, Any], dirs=None, **_: Any) -> Tuple[str, Dict[str, Any]]:
    title = "G18 (H1): does FastV keep *what* but lose *where* in the thinking model? (W1 RefCOCO, R1 TextVQA)"
    needed = ["t-refcoco-full", "t-textvqa-full", "t-refcoco-fastv", "t-textvqa-fastv", "t-refcoco-random",
              "t-textvqa-random"]
    runs, missing = with_baselines(runs, g, needed)
    if missing:
        return _missing(title, missing)
    w_loss_min, r_loss_max, neg_below = float(g["w_loss_min_pts"]), float(g["r_loss_max_pts"]), float(g["negative_below_pts"])
    tests = {"fastv W1": ("t-refcoco-fastv", "t-refcoco-full"), "fastv R1": ("t-textvqa-fastv", "t-textvqa-full"),
             "random W1": ("t-refcoco-random", "t-refcoco-full"), "random R1": ("t-textvqa-random", "t-textvqa-full"),
             "fastv − random W1": ("t-refcoco-fastv", "t-refcoco-random")}
    cmps = {k: compare(runs, a, b) for k, (a, b) in tests.items()}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    dW, dR = cmps["fastv W1"]["diff"], cmps["fastv R1"]["diff"]
    if dW > -neg_below:
        verdict = "negative"
    elif dW <= -w_loss_min and dR >= -r_loss_max:
        verdict = "holds"
    else:
        verdict = "borderline"
    out: Dict[str, Any] = {"gate/d_W1_fastv": round(dW, 1), "gate/d_R1_fastv": round(dR, 1),
                           "gate/d_W1_random": round(cmps["random W1"]["diff"], 1),
                           "gate/d_R1_random": round(cmps["random R1"]["diff"], 1),
                           "gate/p_holm": {k: round(v, 4) for k, v in padj.items()},
                           "gate/verdict": verdict, "gate/pass": verdict == "holds"}
    box_md, box = _box_lines(runs, ["t-refcoco-fastv", "t-refcoco-random"], "t-refcoco-full")
    cov_md, cov = _coverage_lines(runs, ["t-refcoco-fastv", "t-refcoco-random"])
    out["gate/boxes"], out["gate/coverage"] = box, cov
    reading = {"holds": "H1 holds: FastV loses where and keeps what in the thinking model; G19 next.",
               "negative": f"W1 loss below {neg_below:g} points: the split does not carry over to Qwen3-VL-Thinking. "
                           "Stop and write it up as a negative result (human).",
               "borderline": "Between the rules: the plan allows a 50 % budget run only for a borderline result (human)."}
    md = [f"## {title}", "",
          f"Rule: H1 holds if FastV − Full ≤ −{w_loss_min:g} points on W1 and ≥ −{r_loss_max:g} on R1; if the W1 "
          f"loss is below {neg_below:g} points, stop (negative result); otherwise borderline.", "", *CMP_HEAD]
    md += [_cmp_row(k, c, padj[k]) for k, c in cmps.items()]
    md += ["", *_stats_table(runs, needed), *box_md, *cov_md, "",
           f"**G18 verdict: {verdict}** ({'passes' if out['gate/pass'] else 'does not pass'}). {reading[verdict]}"]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G19 (E018): H2

def analyze_g19(runs: Dict[str, Rows], g: Dict[str, Any], dirs=None, **_: Any) -> Tuple[str, Dict[str, Any]]:
    title = "G19 (H2): does the split survive reasoning, and does thinking rescue it? (W2 CountBench, R2 ChartQA)"
    floor, split_m, rescue_m = float(g["floor_min_pts"]), float(g["split_max_pts"]), float(g["rescue_min_pts"])
    t_needed = [f"t-{ds}-{c}" for ds in ("countbench", "chartqa") for c in ("full", "blank", "fastv", "random")]
    i_needed = [f"i-{ds}-{c}" for ds in DATASETS for c in ("full", "fastv", "random")]
    runs, missing = with_baselines(runs, g, t_needed + i_needed)
    if missing:
        return _missing(title, missing)
    floors = {ds: compare(runs, f"t-{ds}-full", f"t-{ds}-blank")["diff"] for ds in ("countbench", "chartqa")}
    out: Dict[str, Any] = {f"gate/floor_pts/{ds}": round(v, 1) for ds, v in floors.items()}
    tests = {f"t fastv {CELL[ds]}": (f"t-{ds}-fastv", f"t-{ds}-full") for ds in ("countbench", "chartqa")}
    tests |= {f"t random {CELL[ds]}": (f"t-{ds}-random", f"t-{ds}-full") for ds in ("countbench", "chartqa")}
    tests |= {f"i fastv {CELL[ds]}": (f"i-{ds}-fastv", f"i-{ds}-full") for ds in DATASETS}
    tests |= {f"i random {CELL[ds]}": (f"i-{ds}-random", f"i-{ds}-full") for ds in DATASETS}
    cmps = {k: compare(runs, a, b) for k, (a, b) in tests.items()}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    split = contrast(runs, [("t-countbench-fastv", "t-countbench-full"), ("t-chartqa-fastv", "t-chartqa-full")], [1, -1])
    # rescue: Instruct's W2 loss − Thinking's W2 loss, per item (both models ran the same items)
    rescue = item_contrast(runs, "t-countbench-fastv", "t-countbench-full", "i-countbench-fastv", "i-countbench-full")
    floor_ok = all(v >= floor for v in floors.values())
    survives = split["value"] <= -split_m
    rescues = rescue["value"] >= rescue_m
    out.update({"gate/d_W2_fastv": round(cmps["t fastv W2"]["diff"], 1), "gate/d_R2_fastv": round(cmps["t fastv R2"]["diff"], 1),
                "gate/split_pts": round(split["value"], 1), "gate/split_ci": [round(split["lo"], 1), round(split["hi"], 1)],
                "gate/rescue_pts": round(rescue["value"], 1), "gate/rescue_ci": [round(rescue["lo"], 1), round(rescue["hi"], 1)],
                "gate/split_survives": survives, "gate/rescues": rescues, "gate/floor_ok": floor_ok,
                "gate/instruct_d_fastv": {CELL[ds]: round(cmps[f"i fastv {CELL[ds]}"]["diff"], 1) for ds in DATASETS},
                "gate/p_holm": {k: round(v, 4) for k, v in padj.items()}})
    if not floor_ok:
        out["gate/verdict"], out["gate/pass"] = "floor_failed", None
        note = ("W2 or R2 is below G17's floor, so the split is not interpretable here: the plan's backup for W2 is "
                "SpatialSense VQA (human).")
    else:
        out["gate/verdict"] = ("survives" if survives else "does_not_survive") + ("+rescue" if rescues else "")
        out["gate/pass"] = survives
        note = ("H2 holds: the split survives reasoning." if survives else
                "H2 fails: on W2/R2 the split does not survive reasoning.") + \
               (" Thinking rescues W2 (its loss is smaller than Instruct's by the rule's margin)." if rescues else
                " Thinking does not rescue W2.")
    md = [f"## {title}", "",
          f"Rules: the split survives if (ΔW2 − ΔR2) ≤ −{split_m:g} points for Thinking (Δ = FastV − Full); Thinking "
          f"rescues if its W2 loss is ≥ {rescue_m:g} points smaller than Instruct's. W2 and R2 must have passed G17's "
          f"floor (≥ {floor:g} points).", "", *CMP_HEAD]
    md += [_cmp_row(k, c, padj[k]) for k, c in cmps.items()]
    md += ["", f"Floor (Thinking, full − blank): W2 {_f(floors['countbench'])}, R2 {_f(floors['chartqa'])} points.",
           f"ΔW2 − ΔR2 (Thinking): {_f(split['value'])} [{_f(split['lo'])}, {_f(split['hi'])}] points.",
           f"Instruct's W2 loss − Thinking's W2 loss (same items, n = {rescue['n']}): {_f(rescue['value'])} "
           f"[{_f(rescue['lo'])}, {_f(rescue['hi'])}] points.", "",
           *_stats_table(runs, t_needed + i_needed), "",
           f"**G19 verdict: {out['gate/verdict']}** ({'passes' if out['gate/pass'] else 'does not pass'}). {note}"]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G20 (E019): H3

def analyze_g20(runs: Dict[str, Rows], g: Dict[str, Any], dirs=None, **_: Any) -> Tuple[str, Dict[str, Any]]:
    title = "G20 (H3): is the *where* loss a selection problem or a budget problem?"
    rec_min, r_tol = float(g["recover_min"]), float(g["r_tolerance_pts"])
    methods = g.get("methods", ["divprune", "downsample"])
    needed = [f"t-{ds}-{c}" for ds in DATASETS for c in ["full", "fastv", *methods]]
    runs, missing = with_baselines(runs, g, needed)
    if missing:
        return _missing(title, missing)
    acc = {c: 100 * mean(score(r) for r in runs[c]) for c in needed}
    out: Dict[str, Any] = {}
    meets = {}
    lines = ["| method | W1 recovery | W2 recovery | R1 vs FastV, pts | R2 vs FastV, pts | visible share (FastV) | meets the rule |",
             "|---|---|---|---|---|---|---|"]
    for m in methods:
        rec = {}
        for ds in ("refcoco", "countbench"):
            loss = acc[f"t-{ds}-full"] - acc[f"t-{ds}-fastv"]
            rec[ds] = (acc[f"t-{ds}-{m}"] - acc[f"t-{ds}-fastv"]) / loss if loss > 0 else None
        rd = {ds: acc[f"t-{ds}-{m}"] - acc[f"t-{ds}-fastv"] for ds in ("textvqa", "chartqa")}
        ok = all(v is not None and v >= rec_min for v in rec.values()) and all(v >= -r_tol for v in rd.values())
        meets[m] = ok
        vis = mean(trace_stats(runs[f"t-{ds}-{m}"])["visible"] for ds in DATASETS)
        vis_f = mean(trace_stats(runs[f"t-{ds}-fastv"])["visible"] for ds in DATASETS)
        out[f"gate/recovery/{m}"] = {CELL[ds]: (None if v is None else round(v, 3)) for ds, v in rec.items()}
        out[f"gate/r_vs_fastv/{m}"] = {CELL[ds]: round(v, 1) for ds, v in rd.items()}
        out[f"gate/visible/{m}"] = round(vis, 4)
        out[f"gate/meets/{m}"] = ok
        lines.append(f"| {m} | {_f(rec['refcoco'], 2)} | {_f(rec['countbench'], 2)} | {_f(rd['textvqa'])} | "
                     f"{_f(rd['chartqa'])} | {_f(vis, 3)} ({_f(vis_f, 3)}) | {'yes' if ok else 'no'} |")
    no_loss = [CELL[ds] for ds in ("refcoco", "countbench") if acc[f"t-{ds}-full"] - acc[f"t-{ds}-fastv"] <= 0]
    tests = {f"{m} − fastv {CELL[ds]}": (f"t-{ds}-{m}", f"t-{ds}-fastv") for m in methods for ds in DATASETS}
    cmps = {k: compare(runs, a, b) for k, (a, b) in tests.items()}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    verdict = "selection" if any(meets.values()) else "budget"
    out.update({"gate/verdict": verdict, "gate/pass": verdict == "selection", "gate/no_fastv_loss_on": no_loss,
                "gate/p_holm": {k: round(v, 4) for k, v in padj.items()}})
    cov_md, cov = _coverage_lines(runs, ["t-refcoco-fastv", *[f"t-refcoco-{m}" for m in methods if m != "downsample"]])
    box_md, box = _box_lines(runs, ["t-refcoco-fastv", *[f"t-refcoco-{m}" for m in methods]], "t-refcoco-full")
    out["gate/coverage"], out["gate/boxes"] = cov, box
    md = [f"## {title}", "",
          f"Rule: a selection problem if one method recovers ≥ {rec_min:g} of FastV's loss on both W cells "
          f"(recovery = (method − FastV) / (Full − FastV)) while staying within {r_tol:g} points of FastV on both R "
          "cells (method ≥ FastV − tolerance). A W cell where FastV lost nothing gives no recovery.", "", *lines, "",
          *CMP_HEAD, *[_cmp_row(k, c, padj[k]) for k, c in cmps.items()], "", *_stats_table(runs, needed),
          *box_md, *cov_md, "",
          f"**G20 verdict: {verdict}**"
          + (f" (FastV lost nothing on {', '.join(no_loss)})" if no_loss else "") + ". "
          + ("H3 holds: spreading the same budget recovers *where*." if verdict == "selection" else
             "H3 fails: neither method recovers *where* at this budget, so it needs dense detail, not better selection.")]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G21 (E020): H4

def analyze_g21(runs: Dict[str, Rows], g: Dict[str, Any], dirs=None, **_: Any) -> Tuple[str, Dict[str, Any]]:
    title = "G21 (H4): does DSTP's decode-time restoration fix *where*? (DSTP vs FastV at DSTP's measured budget)"
    gain_min = float(g["gain_min_pts"])
    needed = [f"t-{ds}-{c}" for ds in ("countbench", "chartqa") for c in ("dstp", "fastv-matched")]
    runs, missing = with_baselines(runs, g, needed)
    if missing:
        return _missing(title, missing)
    cmps = {f"dstp − matched {CELL[ds]}": compare(runs, f"t-{ds}-dstp", f"t-{ds}-fastv-matched")
            for ds in ("countbench", "chartqa")}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    gain = cmps["dstp − matched W2"]["diff"]
    trig = {ds: mean(float(r.get("dstp_triggers") or 0) for r in runs[f"t-{ds}-dstp"]) for ds in ("countbench", "chartqa")}
    vis = {c: trace_stats(runs[c])["visible"] for c in needed}
    fixes = gain >= gain_min
    out = {"gate/gain_W2": round(gain, 1), "gate/gain_R2": round(cmps["dstp − matched R2"]["diff"], 1),
           "gate/triggers_mean": {CELL[k]: round(v, 2) for k, v in trig.items()},
           "gate/visible": {k: round(v, 4) for k, v in vis.items()},
           "gate/p_holm": {k: round(v, 4) for k, v in padj.items()},
           "gate/verdict": "fixes" if fixes else "does_not_fix", "gate/pass": fixes}
    md = [f"## {title}", "",
          f"Rule: restoration does not fix *where* if DSTP's gain over FastV at DSTP's measured budget on W2 is below "
          f"{gain_min:g} points.", "", *CMP_HEAD, *[_cmp_row(k, c, padj[k]) for k, c in cmps.items()], "",
          "Mean DSTP triggers per trace: " + ", ".join(f"{CELL[k]} {_f(v, 2)}" for k, v in trig.items()) + ".", "",
          *_stats_table(runs, needed), "",
          f"**G21 verdict: {out['gate/verdict']}**. "
          + ("H4: DSTP recovers location when the budget matches; next, when it fires on W2 traces." if fixes else
             "H4: DSTP does not fix *where* (consistent with the blind-trigger finding); trigger design becomes part "
             "of the method.")]
    return "\n".join(md), out


ANALYZERS = {"G17": analyze_g17, "G18": analyze_g18, "G19": analyze_g19, "G20": analyze_g20, "G21": analyze_g21}
