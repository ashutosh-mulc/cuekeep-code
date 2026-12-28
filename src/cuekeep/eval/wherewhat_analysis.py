"""Analyses of the "where vs what" experiments (E016 to E020, gates G17 to G21).

A condition is named <model>-<dataset>-<method>. The model is t (Qwen3-VL-4B-Thinking) or i (Instruct). The
datasets are refcoco (W1), countbench (W2), textvqa (R1) and chartqa (R2). The methods are full, blank,
random, fastv, divprune, downsample, dstp and fastv-matched. A gate reads its own runs, and for conditions it
does not repeat it reads the finished runs of the experiments listed in gate.baseline_runs.

Comparisons are paired by item: the difference of mean scores in points, a bootstrap 95 % confidence
interval over items, and an exact sign test on the items that differ (McNemar's test when scores are 0 or 1).
The p values are Holm adjusted within a gate. The decision rules use the point estimates, as pre-registered.

Every analysis is repeated on the items where the image changes the answer: right with the full image and
wrong with the gray one in E016 (the filtered/* keys and a last section of analysis.md). This is only a
report, never the decision. The runs themselves are not filtered, so the filter can change without a rerun
(gate.item_filter, see ITEM_FILTER_DEFAULTS)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from .gate_stats import mcnemar_exact, paired_diff

Rows = list[dict[str, Any]]
CELL = {"refcoco": "W1", "countbench": "W2", "textvqa": "R1", "chartqa": "R2"}
DATASETS = ("refcoco", "textvqa", "countbench", "chartqa")


# ----------------------------------------------------------------------------- reading runs


def run_finished(d: Path) -> bool:
    from ..tracking.run import read_json

    return (read_json(Path(d) / "meta.json") or {}).get("status") == "ok"


def with_baselines(
    runs: dict[str, Rows], g: dict[str, Any], needed: Sequence[str]
) -> tuple[dict[str, Rows], list[str]]:
    """This experiment's runs plus the needed conditions found finished in `g['baseline_runs']` folders."""
    from ..tracking import resolve_path

    out = dict(runs)
    for c in needed:
        if c in out:
            continue
        for base in g.get("baseline_runs") or []:
            d = resolve_path(base) / c
            if (d / "results.jsonl").exists() and run_finished(d):
                out[c] = current_rows(d)
                break
    return out, [c for c in needed if c not in out]


def score(r: dict[str, Any]) -> float:
    return float(r["score"]) if r.get("score") is not None else float(bool(r.get("correct")))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(p, key=lambda k: p[k])
    m, run, adj = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


def compare(runs: dict[str, Rows], a: str, b: str, n_boot: int = 10000, seed: int = 0) -> dict[str, Any]:
    """a minus b in points over the items both ran."""
    A, B = {r["id"]: r for r in runs[a]}, {r["id"]: r for r in runs[b]}
    ids = sorted(set(A) & set(B))
    x, y = [score(A[i]) for i in ids], [score(B[i]) for i in ids]
    pd = paired_diff(x, y, n_boot=n_boot, seed=seed)
    up, down = sum(1 for u, v in zip(x, y) if u > v), sum(1 for u, v in zip(x, y) if u < v)
    return {
        "a": a,
        "b": b,
        "n": len(ids),
        "acc_a": 100 * mean(x) if x else float("nan"),
        "acc_b": 100 * mean(y) if y else float("nan"),
        "diff": 100 * pd["diff"],
        "lo": 100 * pd["lo"],
        "hi": 100 * pd["hi"],
        "a_better": up,
        "b_better": down,
        "p": mcnemar_exact(up, down),
    }


def contrast(
    runs: dict[str, Rows], pairs: Sequence[tuple[str, str]], signs: Sequence[float], n_boot: int = 10000, seed: int = 0
) -> dict[str, float]:
    """A signed sum of paired differences over different item sets, each resampled over its own items."""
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


def item_contrast(
    runs: dict[str, Rows], a1: str, b1: str, a2: str, b2: str, n_boot: int = 10000, seed: int = 0
) -> dict[str, float]:
    """(a1 - b1) - (a2 - b2) per item, over the items all four runs share (two models on the same items)."""
    R = [{r["id"]: r for r in runs[c]} for c in (a1, b1, a2, b2)]
    ids = sorted(set.intersection(*(set(x) for x in R)))
    x = [score(R[0][i]) - score(R[1][i]) for i in ids]
    y = [score(R[2][i]) - score(R[3][i]) for i in ids]
    pd = paired_diff(x, y, n_boot=n_boot, seed=seed)
    return {"n": len(ids), "value": 100 * pd["diff"], "lo": 100 * pd["lo"], "hi": 100 * pd["hi"]}


def _share(values: Sequence[Any]) -> float | None:
    """The share of True among the values that are not None (None: a model without a thinking phase)."""
    v = [bool(x) for x in values if x is not None]
    return mean(v) if v else None


def trace_stats(rows: Rows) -> dict[str, Any]:
    """Summary numbers of one condition's rows: score, trace length, cap hits, closed thinking, parsed answers,
    visible share of the image and time per item."""
    n = len(rows)
    toks = [r["output_tokens"] for r in rows]
    return {
        "n": n,
        "score": 100 * mean(score(r) for r in rows) if n else float("nan"),
        "tokens_mean": mean(toks) if n else float("nan"),
        "tokens_median": median(toks) if n else float("nan"),
        "hit_cap": mean(bool(r["hit_cap"]) for r in rows) if n else float("nan"),
        "think_closed": _share([None if r.get("model_key") == "instruct" else r.get("think_closed") for r in rows]),
        "parsed": mean(bool(r.get("parsed")) for r in rows) if n else float("nan"),
        "visible": mean(float(r["visible_visual_frac"]) for r in rows) if n else float("nan"),
        "s_per_item": mean(float(r["wall_clock_s"]) for r in rows) if n else float("nan"),
    }


# ----------------------------------------------------------------------------- RefCOCO diagnostics


def box_diagnostics(runs: dict[str, Rows], cond: str, full: str) -> dict[str, Any]:
    """How cond's boxes differ from the full model's on the same items, in 0 to 1000 coordinates: overlap (IoU),
    area ratio and the shift of each edge (positive is right or down), grouped by whether the full model's box
    sits in the top, middle or bottom third of the image."""
    F, C = {r["id"]: r for r in runs[full]}, {r["id"]: r for r in runs[cond]}
    from .wherewhat_scoring import box_iou

    ious, areas = [], []
    shifts: dict[str, dict[str, list[float]]] = {
        t: {e: [] for e in ("left", "top", "right", "bottom")} for t in ("top", "middle", "bottom")
    }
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
    return {
        "n": len(ious),
        "iou_median": median(ious) if ious else None,
        "area_ratio_median": median(areas) if areas else None,
        "shift_mean": {
            t: {e: (round(mean(v), 1) if v else None) for e, v in es.items()} | {"n": len(es["top"])}
            for t, es in shifts.items()
        },
    }


def coverage(rows: Rows) -> dict[str, Any]:
    """Mean share of the GT box's interior and border-ring cells the kept set keeps (RefCOCO)."""
    inner = [r["cover_interior"] for r in rows if r.get("cover_interior") is not None]
    ring = [r["cover_border"] for r in rows if r.get("cover_border") is not None]
    both = [r for r in rows if r.get("cover_interior") is not None and r.get("cover_border") is not None]
    return {
        "n_ring": len(ring),
        "n_interior": len(inner),
        "interior": mean(inner) if inner else None,
        "border": mean(ring) if ring else None,
        "outside": mean(r["cover_outside"] for r in rows if r.get("cover_outside") is not None)
        if any(r.get("cover_outside") is not None for r in rows)
        else None,
        "interior_gt_border_share": (mean(r["cover_interior"] > r["cover_border"] for r in both) if both else None),
    }


# ----------------------------------------------------------------------------- formatting


def _f(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _cmp_row(label: str, c: dict[str, Any], padj: float | None) -> str:
    return (
        f"| {label} | {c['n']} | {_f(c['acc_a'])} | {_f(c['acc_b'])} | {_f(c['diff'])} [{_f(c['lo'])}, "
        f"{_f(c['hi'])}] | {c['a_better']}/{c['b_better']} | {_f(c['p'], 3)} | {_f(padj, 3)} |"
    )


CMP_HEAD = [
    "| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |",
    "|---|---|---|---|---|---|---|---|",
]


def _stats_table(runs: dict[str, Rows], conds: Sequence[str]) -> list[str]:
    """The markdown table of trace_stats for the listed conditions."""
    out = [
        (
            "| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | "
            "visible visual share | s per item |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in conds:
        if c not in runs:
            continue
        s = trace_stats(runs[c])
        out.append(
            f"| {c} | {s['n']} | {_f(s['score'])} | {_f(s['tokens_mean'], 0)} / {_f(s['tokens_median'], 0)} | "
            f"{_f(100 * s['hit_cap'])} % | {'n/a' if s['think_closed'] is None else _f(100 * s['think_closed']) + ' %'} | {_f(100 * s['parsed'])} % | "
            f"{_f(s['visible'], 3)} | {_f(s['s_per_item'], 0)} |"
        )
    return out


def _box_lines(runs: dict[str, Rows], conds: Sequence[str], full: str) -> tuple[list[str], dict[str, Any]]:
    """The table that compares each condition's RefCOCO boxes with Full's, and the numbers behind it."""
    out = [
        "",
        (
            "RefCOCO boxes against Full's (0–1000 coordinates; edge shifts in ‰ of the image side, + = right/down, "
            "by the vertical third of Full's box centre):"
        ),
        "",
        "| condition | n | median IoU with Full | median area ratio | third | n | left | top | right | bottom |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    summ: dict[str, Any] = {}
    for c in conds:
        if c not in runs or full not in runs:
            continue
        b = box_diagnostics(runs, c, full)
        summ[c] = b
        for k, t in enumerate(("top", "middle", "bottom")):
            s = b["shift_mean"][t]
            lead = (
                f"| {c} | {b['n']} | {_f(b['iou_median'], 3)} | {_f(b['area_ratio_median'], 3)} |"
                if k == 0
                else "| | | | |"
            )
            out.append(
                f"{lead} {t} | {s['n']} | {_f(s['left'])} | {_f(s['top'])} | {_f(s['right'])} | {_f(s['bottom'])} |"
            )
    return out, summ


def _coverage_lines(runs: dict[str, Rows], conds: Sequence[str]) -> tuple[list[str], dict[str, Any]]:
    """The table of how much of the gold box each condition kept, and the numbers behind it."""
    out = [
        "",
        (
            "Kept-token map on RefCOCO: mean share of the GT box's cells kept (interior, border ring, outside the "
            "box). Prediction: FastV keeps the interior and drops the border; DivPrune keeps both."
        ),
        "",
        "| condition | items (ring / interior) | interior | border ring | outside | items with interior > border |",
        "|---|---|---|---|---|---|",
    ]
    summ: dict[str, Any] = {}
    for c in conds:
        if c not in runs:
            continue
        v = coverage(runs[c])
        summ[c] = v
        out.append(
            f"| {c} | {v['n_ring']} / {v['n_interior']} | {_f(v['interior'], 3)} | {_f(v['border'], 3)} | "
            f"{_f(v['outside'], 3)} | {_f(None if v['interior_gt_border_share'] is None else 100 * v['interior_gt_border_share'])} % |"
        )
    return out, summ


def _missing(md_title: str, missing: Sequence[str]) -> tuple[str, dict[str, Any]]:
    md = (
        f"## {md_title}\n\nNot computed: these conditions have no finished run here or in `gate.baseline_runs`: "
        f"{', '.join(missing)}."
    )
    return md, {"gate/pass": None, "gate/verdict": "incomplete", "gate/missing": list(missing)}


# ----------------------------------------------------------------------------- G17 (E016): floor and trace length


def analyze_g17(runs: dict[str, Rows], g: dict[str, Any], dirs=None, **_: Any) -> tuple[str, dict[str, Any]]:
    """G17 (E016): how much each dataset's score drops without the image, which decides the datasets that are kept."""
    floor = float(g["floor_min_pts"])
    models = g.get("models", ["t", "i"])
    needed = [f"{m}-{ds}-{c}" for m in models for ds in DATASETS for c in ("full", "blank")]
    title = "G17: does each task need the image? (Full − No image, and trace lengths)"
    missing = [c for c in needed if c not in runs]
    if missing:
        return _missing(title, missing)
    out: dict[str, Any] = {}
    p: dict[str, float] = {}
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
    plan = {
        "G18": [("t", "refcoco", 2), ("t", "textvqa", 2)],
        "G19": [("t", "countbench", 2), ("t", "chartqa", 2)] + [("i", ds, 2) for ds in DATASETS if "i" in models],
        "G20": [("t", ds, 2) for ds in DATASETS],
        "G21": [("t", "countbench", 2), ("t", "chartqa", 2)],
    }
    est = {k: round(sum(sec[(m, ds)] * n * k_ for m, ds, k_ in v) / jobs / 3600, 1) for k, v in plan.items()}
    out["gate/est_hours"] = est
    out["gate/pass"] = keep["refcoco"] and keep["textvqa"]
    out["gate/verdict"] = (
        "W1 and R1 kept" if out["gate/pass"] else "W1 or R1 below the floor: G18 cannot run as planned (human)"
    )
    md = [
        f"## {title}",
        "",
        f"Floor rule (Thinking): keep a dataset only if Full − No image ≥ {floor:g} points. Instruct is reported.",
        "",
        *CMP_HEAD,
    ]
    for (m, ds), c in cmps.items():
        md.append(_cmp_row(f"{m} {CELL[ds]} {ds}: full − blank", c, padj[f"{m}-{ds}"]))
    md += [
        "",
        "Kept (Thinking): " + ", ".join(f"{CELL[ds]} {ds} {'yes' if keep[ds] else 'NO'}" for ds in DATASETS) + ".",
        "",
        *_stats_table(runs, needed),
        "",
        f"Estimated wall time of the later gates ({n} items, {jobs} conditions at a time, from Full's seconds per "
        "item; pruned conditions can run longer or shorter): " + ", ".join(f"{k} {v} h" for k, v in est.items()) + ".",
        "",
        f"**G17 {'PASSES' if out['gate/pass'] else 'FAILS'}**: {out['gate/verdict']}.",
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G18 (E017): H1


def analyze_g18(
    runs: dict[str, Rows], g: dict[str, Any], dirs=None, brief: bool = False, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G18 (E017): whether FastV loses on locating (RefCOCO) but not on reading (TextVQA)."""
    title = "G18 (H1): does FastV keep *what* but lose *where* in the thinking model? (W1 RefCOCO, R1 TextVQA)"
    needed = [
        "t-refcoco-full",
        "t-textvqa-full",
        "t-refcoco-fastv",
        "t-textvqa-fastv",
        "t-refcoco-random",
        "t-textvqa-random",
    ]
    runs, missing = with_baselines(runs, g, needed)
    if missing:
        return _missing(title, missing)
    w_loss_min, r_loss_max, neg_below = (
        float(g["w_loss_min_pts"]),
        float(g["r_loss_max_pts"]),
        float(g["negative_below_pts"]),
    )
    tests = {
        "fastv W1": ("t-refcoco-fastv", "t-refcoco-full"),
        "fastv R1": ("t-textvqa-fastv", "t-textvqa-full"),
        "random W1": ("t-refcoco-random", "t-refcoco-full"),
        "random R1": ("t-textvqa-random", "t-textvqa-full"),
        "fastv − random W1": ("t-refcoco-fastv", "t-refcoco-random"),
    }
    cmps = {k: compare(runs, a, b) for k, (a, b) in tests.items()}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    dW, dR = cmps["fastv W1"]["diff"], cmps["fastv R1"]["diff"]
    if dW > -neg_below:
        verdict = "negative"
    elif dW <= -w_loss_min and dR >= -r_loss_max:
        verdict = "holds"
    else:
        verdict = "borderline"
    out: dict[str, Any] = {
        "gate/d_W1_fastv": round(dW, 1),
        "gate/d_R1_fastv": round(dR, 1),
        "gate/d_W1_random": round(cmps["random W1"]["diff"], 1),
        "gate/d_R1_random": round(cmps["random R1"]["diff"], 1),
        "gate/p_holm": {k: round(v, 4) for k, v in padj.items()},
        "gate/verdict": verdict,
        "gate/pass": verdict == "holds",
    }
    box_md, box = _box_lines(runs, ["t-refcoco-fastv", "t-refcoco-random"], "t-refcoco-full")
    cov_md, cov = _coverage_lines(runs, ["t-refcoco-fastv", "t-refcoco-random"])
    out["gate/boxes"], out["gate/coverage"] = box, cov
    reading = {
        "holds": "H1 holds: FastV loses where and keeps what in the thinking model; G19 next.",
        "negative": f"W1 loss below {neg_below:g} points: the split does not carry over to Qwen3-VL-Thinking. "
        "Stop and write it up as a negative result (human).",
        "borderline": "Between the rules: the plan allows a 50 % budget run only for a borderline result (human).",
    }
    if verdict == "borderline" and dW <= -w_loss_min and dR < -r_loss_max:
        reading["borderline"] = (
            "FastV loses both where and what, so the split does not hold; by the pre-registration "
            "this is 'otherwise', labelled borderline (human)."
        )
    md = [
        f"## {title}",
        "",
        (
            f"Rule: H1 holds if FastV − Full ≤ −{w_loss_min:g} points on W1 and ≥ −{r_loss_max:g} on R1; if the W1 "
            f"loss is below {neg_below:g} points, stop (negative result); otherwise borderline."
        ),
        "",
        *CMP_HEAD,
    ]
    md += [_cmp_row(k, c, padj[k]) for k, c in cmps.items()]
    md += [
        "",
        *([] if brief else [*_stats_table(runs, needed), *box_md, *cov_md, ""]),
        f"**G18 verdict: {verdict}** ({'passes' if out['gate/pass'] else 'does not pass'}). {reading[verdict]}",
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G19 (E018): H2


def analyze_g19(
    runs: dict[str, Rows], g: dict[str, Any], dirs=None, brief: bool = False, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G19 (E018): whether the split also shows on counting and charts, and whether the counting loss is smaller
    with thinking than for Instruct."""
    title = "G19 (H2): does the split survive reasoning, and does thinking rescue it? (W2 CountBench, R2 ChartQA)"
    floor, split_m, rescue_m = float(g["floor_min_pts"]), float(g["split_max_pts"]), float(g["rescue_min_pts"])
    t_needed = [f"t-{ds}-{c}" for ds in ("countbench", "chartqa") for c in ("full", "blank", "fastv", "random")]
    i_needed = [f"i-{ds}-{c}" for ds in DATASETS for c in ("full", "fastv", "random")]
    runs, missing = with_baselines(runs, g, t_needed + i_needed)
    if missing:
        return _missing(title, missing)
    floors = {ds: compare(runs, f"t-{ds}-full", f"t-{ds}-blank")["diff"] for ds in ("countbench", "chartqa")}
    out: dict[str, Any] = {f"gate/floor_pts/{ds}": round(v, 1) for ds, v in floors.items()}
    tests = {f"t fastv {CELL[ds]}": (f"t-{ds}-fastv", f"t-{ds}-full") for ds in ("countbench", "chartqa")}
    tests |= {f"t random {CELL[ds]}": (f"t-{ds}-random", f"t-{ds}-full") for ds in ("countbench", "chartqa")}
    tests |= {f"i fastv {CELL[ds]}": (f"i-{ds}-fastv", f"i-{ds}-full") for ds in DATASETS}
    tests |= {f"i random {CELL[ds]}": (f"i-{ds}-random", f"i-{ds}-full") for ds in DATASETS}
    cmps = {k: compare(runs, a, b) for k, (a, b) in tests.items()}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    split = contrast(
        runs, [("t-countbench-fastv", "t-countbench-full"), ("t-chartqa-fastv", "t-chartqa-full")], [1, -1]
    )
    # rescue: Instruct's loss on W2 minus Thinking's loss on W2, per item (both models ran the same items)
    rescue = item_contrast(runs, "t-countbench-fastv", "t-countbench-full", "i-countbench-fastv", "i-countbench-full")
    floor_ok = all(v >= floor for v in floors.values())
    survives = split["value"] <= -split_m
    rescues = rescue["value"] >= rescue_m
    out.update(
        {
            "gate/d_W2_fastv": round(cmps["t fastv W2"]["diff"], 1),
            "gate/d_R2_fastv": round(cmps["t fastv R2"]["diff"], 1),
            "gate/split_pts": round(split["value"], 1),
            "gate/split_ci": [round(split["lo"], 1), round(split["hi"], 1)],
            "gate/rescue_pts": round(rescue["value"], 1),
            "gate/rescue_ci": [round(rescue["lo"], 1), round(rescue["hi"], 1)],
            "gate/split_survives": survives,
            "gate/rescues": rescues,
            "gate/floor_ok": floor_ok,
            "gate/instruct_d_fastv": {CELL[ds]: round(cmps[f"i fastv {CELL[ds]}"]["diff"], 1) for ds in DATASETS},
            "gate/p_holm": {k: round(v, 4) for k, v in padj.items()},
        }
    )
    if not floor_ok:
        out["gate/verdict"], out["gate/pass"] = "floor_failed", None
        note = (
            "W2 or R2 is below G17's floor, so the split is not interpretable here: the plan's backup for W2 is "
            "SpatialSense VQA (human)."
        )
    else:
        out["gate/verdict"] = ("survives" if survives else "does_not_survive") + ("+rescue" if rescues else "")
        out["gate/pass"] = survives
        note = (
            "H2 holds: the split survives reasoning."
            if survives
            else "H2 fails: on W2/R2 the split does not survive reasoning."
        ) + (
            " Thinking rescues W2 (its loss is smaller than Instruct's by the rule's margin)."
            if rescues
            else " Thinking does not rescue W2."
        )
    md = [
        f"## {title}",
        "",
        (
            f"Rules: the split survives if (ΔW2 − ΔR2) ≤ −{split_m:g} points for Thinking (Δ = FastV − Full); Thinking "
            f"rescues if its W2 loss is ≥ {rescue_m:g} points smaller than Instruct's. W2 and R2 must have passed G17's "
            f"floor (≥ {floor:g} points)."
        ),
        "",
        *CMP_HEAD,
    ]
    md += [_cmp_row(k, c, padj[k]) for k, c in cmps.items()]
    md += [
        "",
        f"Floor (Thinking, full − blank): W2 {_f(floors['countbench'])}, R2 {_f(floors['chartqa'])} points.",
        f"ΔW2 − ΔR2 (Thinking): {_f(split['value'])} [{_f(split['lo'])}, {_f(split['hi'])}] points.",
        (
            f"Instruct's W2 loss − Thinking's W2 loss (same items, n = {rescue['n']}): {_f(rescue['value'])} "
            f"[{_f(rescue['lo'])}, {_f(rescue['hi'])}] points."
        ),
        "",
        *([] if brief else [*_stats_table(runs, t_needed + i_needed), ""]),
        f"**G19 verdict: {out['gate/verdict']}** ({'passes' if out['gate/pass'] else 'does not pass'}). {note}",
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G20 (E019): H3


def analyze_g20(
    runs: dict[str, Rows], g: dict[str, Any], dirs=None, brief: bool = False, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G20 (E019): whether DivPrune or Downsample recovers FastV's locating loss at the same budget without losing
    on reading."""
    title = "G20 (H3): is the *where* loss a selection problem or a budget problem?"
    rec_min, r_tol = float(g["recover_min"]), float(g["r_tolerance_pts"])
    methods = list(g.get("methods", ["divprune", "downsample"]))
    reported = list(g.get("report_only") or [])  # shown beside the methods, never part of the verdict
    cells = tuple(g.get("datasets") or DATASETS)  # E019 Amendment 2: W1 and R1 only, after G19 failed
    W = [ds for ds in ("refcoco", "countbench") if ds in cells]
    R = [ds for ds in ("textvqa", "chartqa") if ds in cells]
    if not W or not R or set(cells) - set(DATASETS):
        raise ValueError(f"gate.datasets needs at least one W and one R dataset of {DATASETS}, got {cells}")
    shown = [*methods, *reported]
    needed = [f"t-{ds}-{c}" for ds in cells for c in ["full", "fastv", *shown]]
    runs, missing = with_baselines(runs, g, needed)
    if missing:
        return _missing(title, missing)
    acc = {c: 100 * mean(score(r) for r in runs[c]) for c in needed}
    out: dict[str, Any] = {}
    meets = {}
    lines = [
        "| method | "
        + " | ".join([f"{CELL[ds]} recovery" for ds in W] + [f"{CELL[ds]} vs FastV, pts" for ds in R])
        + " | visible share (FastV) | meets the rule |",
        "|---|" + "---|" * (len(W) + len(R) + 2),
    ]
    for m in shown:
        rec = {}
        for ds in W:
            loss = acc[f"t-{ds}-full"] - acc[f"t-{ds}-fastv"]
            rec[ds] = (acc[f"t-{ds}-{m}"] - acc[f"t-{ds}-fastv"]) / loss if loss > 0 else None
        rd = {ds: acc[f"t-{ds}-{m}"] - acc[f"t-{ds}-fastv"] for ds in R}
        ok = all(v is not None and v >= rec_min for v in rec.values()) and all(v >= -r_tol for v in rd.values())
        if m in methods:
            meets[m] = ok
        vis = mean(trace_stats(runs[f"t-{ds}-{m}"])["visible"] for ds in cells)
        vis_f = mean(trace_stats(runs[f"t-{ds}-fastv"])["visible"] for ds in cells)
        out[f"gate/recovery/{m}"] = {CELL[ds]: (None if v is None else round(v, 3)) for ds, v in rec.items()}
        out[f"gate/r_vs_fastv/{m}"] = {CELL[ds]: round(v, 1) for ds, v in rd.items()}
        out[f"gate/visible/{m}"] = round(vis, 4)
        if m in methods:
            out[f"gate/meets/{m}"] = ok
        lines.append(
            f"| {m} | "
            + " | ".join([_f(v, 2) for v in rec.values()] + [_f(v) for v in rd.values()])
            + f" | {_f(vis, 3)} ({_f(vis_f, 3)}) | "
            + (("yes" if ok else "no") if m in methods else "reported only")
            + " |"
        )
    no_loss = [CELL[ds] for ds in W if acc[f"t-{ds}-full"] - acc[f"t-{ds}-fastv"] <= 0]
    tests = {f"{m} − fastv {CELL[ds]}": (f"t-{ds}-{m}", f"t-{ds}-fastv") for m in shown for ds in cells}
    cmps = {k: compare(runs, a, b) for k, (a, b) in tests.items()}
    padj = holm({k: c["p"] for k, c in cmps.items()})
    verdict = "selection" if any(meets.values()) else "budget"
    out.update(
        {
            "gate/verdict": verdict,
            "gate/pass": verdict == "selection",
            "gate/no_fastv_loss_on": no_loss,
            "gate/p_holm": {k: round(v, 4) for k, v in padj.items()},
        }
    )
    cov_md, cov = _coverage_lines(runs, ["t-refcoco-fastv", *[f"t-refcoco-{m}" for m in shown if m != "downsample"]])
    box_md, box = _box_lines(runs, ["t-refcoco-fastv", *[f"t-refcoco-{m}" for m in shown]], "t-refcoco-full")
    names = {k: ("both " + k + " cells" if len(v) == 2 else CELL[v[0]]) for k, v in (("W", W), ("R", R))}
    out["gate/coverage"], out["gate/boxes"] = cov, box
    md = [
        f"## {title}",
        "",
        (
            f"Rule: a selection problem if one method recovers ≥ {rec_min:g} of FastV's loss on {names['W']} "
            f"(recovery = (method − FastV) / (Full − FastV)) while staying within {r_tol:g} points of FastV on {names['R']} "
            "(method ≥ FastV − tolerance). A W cell where FastV lost nothing gives no recovery."
        ),
        "",
        *lines,
        "",
        *CMP_HEAD,
        *[_cmp_row(k, c, padj[k]) for k, c in cmps.items()],
        "",
        *([] if brief else [*_stats_table(runs, needed), *box_md, *cov_md, ""]),
        f"**G20 verdict: {verdict}**"
        + (f" (FastV lost nothing on {', '.join(no_loss)})" if no_loss else "")
        + ". "
        + (
            "H3 holds: spreading the same budget recovers *where*."
            if verdict == "selection"
            else "H3 fails: neither method meets the rule at this budget. Read the recovery and R columns to see which part failed."
        ),
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G21 (E020): H4


def analyze_g21(
    runs: dict[str, Rows], g: dict[str, Any], dirs=None, brief: bool = False, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G21 (E020): whether DSTP scores higher than FastV at DSTP's measured budget on counting."""
    title = "G21 (H4): does DSTP's decode-time restoration fix *where*? (DSTP vs FastV at DSTP's measured budget)"
    gain_min = float(g["gain_min_pts"])
    needed = [f"t-{ds}-{c}" for ds in ("countbench", "chartqa") for c in ("dstp", "fastv-matched")]
    runs, missing = with_baselines(runs, g, needed)
    if missing:
        return _missing(title, missing)
    cmps = {
        f"dstp − matched {CELL[ds]}": compare(runs, f"t-{ds}-dstp", f"t-{ds}-fastv-matched")
        for ds in ("countbench", "chartqa")
    }
    padj = holm({k: c["p"] for k, c in cmps.items()})
    gain = cmps["dstp − matched W2"]["diff"]
    trig = {
        ds: mean(float(r.get("dstp_triggers") or 0) for r in runs[f"t-{ds}-dstp"]) for ds in ("countbench", "chartqa")
    }
    vis = {c: trace_stats(runs[c])["visible"] for c in needed}
    fixes = gain >= gain_min
    out = {
        "gate/gain_W2": round(gain, 1),
        "gate/gain_R2": round(cmps["dstp − matched R2"]["diff"], 1),
        "gate/triggers_mean": {CELL[k]: round(v, 2) for k, v in trig.items()},
        "gate/visible": {k: round(v, 4) for k, v in vis.items()},
        "gate/p_holm": {k: round(v, 4) for k, v in padj.items()},
        "gate/verdict": "fixes" if fixes else "does_not_fix",
        "gate/pass": fixes,
    }
    md = [
        f"## {title}",
        "",
        (
            f"Rule: restoration does not fix *where* if DSTP's gain over FastV at DSTP's measured budget on W2 is below "
            f"{gain_min:g} points."
        ),
        "",
        *CMP_HEAD,
        *[_cmp_row(k, c, padj[k]) for k, c in cmps.items()],
        "",
        "Mean DSTP triggers per trace: " + ", ".join(f"{CELL[k]} {_f(v, 2)}" for k, v in trig.items()) + ".",
        "",
        *([] if brief else [*_stats_table(runs, needed), ""]),
        f"**G21 verdict: {out['gate/verdict']}**. "
        + (
            "H4: DSTP recovers location when the budget matches; next, when it fires on W2 traces."
            if fixes
            else "H4: DSTP does not fix *where* (consistent with the blind-trigger finding); trigger design becomes part "
            "of the method."
        ),
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- item-level filter (2026-12-22)

ITEM_FILTER_DEFAULTS: dict[str, Any] = {
    "source": "runs/E016-where-what-floor",  # E016 ran Full and No image for both models on all four datasets
    "rerun_source": "runs/E023-where-what-noise-floor",  # E023 runs Full again (`<model>-<dataset>-full-rerun`)
    "rule": "image_needed",  # see FILTER_RULES
    "right_min": 0.5,  # "right" means a score of at least 0.5: correct for 0 or 1 metrics, at least 2 annotators on TextVQA
}
FILTER_RULES = {
    "image_needed": "right with the full image and wrong with the gray one",
    "blank_wrong": "wrong with the gray one",
}
FULL_RELATIVE = {"G18", "G19", "G20"}  # gates whose quantities are differences from Full
FILTER_NOTE = (
    "No threshold is applied here (F7, review of 2026-12-22): the gate's rules were set for all items, and "
    "a filtered population has other base rates. `image_needed` keeps only items Full got right, so a "
    "difference from Full read on that same run is biased toward a loss: a rerun of Full would lose some "
    "of them by chance alone. Where E023's rerun of Full exists, Full is read from the rerun (the items "
    "are chosen on one run and measured on another), which removes that bias. Differences between two "
    "pruned conditions (FastV − Random, a method − FastV) carry no such bias either way."
)


def parse_condition(name: str) -> tuple[str, str, str] | None:
    """Split a folder name <model>-<dataset>-<method> into its parts. None for any other name."""
    parts = name.split("-", 2)
    if len(parts) == 3 and parts[0] in ("t", "i") and parts[1] in DATASETS and parts[2]:
        return parts[0], parts[1], parts[2]
    return None


def item_filter_settings(g: dict[str, Any]) -> dict[str, Any]:
    s = {**ITEM_FILTER_DEFAULTS, **(g.get("item_filter") or {})}
    if s["rule"] not in FILTER_RULES:
        raise ValueError(f"gate.item_filter.rule must be one of {sorted(FILTER_RULES)}, got {s['rule']!r}")
    s["right_min"] = float(s["right_min"])
    return s


def with_all_baselines(runs: dict[str, Rows], folders: Sequence[str]) -> dict[str, Rows]:
    """`runs` plus every finished `<model>-<dataset>-<method>` condition found in `folders`. A condition already in
    `runs`, or in an earlier folder, wins: the precedence of `with_baselines`."""
    from ..tracking import resolve_path

    out = dict(runs)
    for base in folders:
        root = resolve_path(base)
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if d.name in out or parse_condition(d.name) is None:
                continue
            if (d / "results.jsonl").exists() and run_finished(d):
                out[d.name] = current_rows(d)
    return out


def filter_ids(runs: dict[str, Rows], model: str, ds: str, rule: str, right_min: float) -> set | None:
    """The items of (model, dataset) that pass `rule`, from that model's Full and No-image runs (None if either is
    missing). Only items both runs scored are considered."""
    full, blank = runs.get(f"{model}-{ds}-full"), runs.get(f"{model}-{ds}-blank")
    if full is None or blank is None:
        return None
    F = {r["id"]: score(r) for r in full}
    B = {r["id"]: score(r) for r in blank}
    both = set(F) & set(B)
    if rule == "image_needed":
        return {i for i in both if F[i] >= right_min and B[i] < right_min}
    return {i for i in both if B[i] < right_min}


def filter_runs(
    runs: dict[str, Rows], rule: str, right_min: float
) -> tuple[dict[str, Rows], dict[tuple[str, str], set | None], dict[tuple[str, str], str]]:
    """Every condition restricted to its own model's and dataset's kept items. A condition whose (model, dataset)
    has no Full or No-image run is left out, so an analysis that needs it reports itself incomplete. When the rule
    reads Full's run (`image_needed`) and `<model>-<dataset>-full-rerun` exists, Full is read from the rerun.
    Returns the filtered runs, the kept ids per cell, and where each cell's Full was read."""
    keep: dict[tuple[str, str], set | None] = {}
    full_from: dict[tuple[str, str], str] = {}
    out: dict[str, Rows] = {}
    for c, rows in runs.items():
        p = parse_condition(c)
        if p is None or p[2].endswith("-rerun"):
            continue
        cell = (p[0], p[1])
        if cell not in keep:
            keep[cell] = filter_ids(runs, p[0], p[1], rule, right_min)
            rerun = runs.get(f"{p[0]}-{p[1]}-full-rerun")
            full_from[cell] = (
                "its own run (the rule does not read Full)"
                if rule != "image_needed"
                else "E023's rerun (unbiased)"
                if rerun is not None
                else "the run the items were chosen on (biased toward a loss)"
            )
        if not keep[cell]:  # no Full or No-image run, or no item passes the rule
            continue
        if p[2] == "full" and rule == "image_needed" and f"{p[0]}-{p[1]}-full-rerun" in runs:
            rows = runs[f"{p[0]}-{p[1]}-full-rerun"]
        out[c] = [r for r in rows if r["id"] in keep[cell]]
    return out, keep, full_from


def _filter_table(
    runs: dict[str, Rows],
    keep: dict[tuple[str, str], set | None],
    right_min: float,
    full_from: dict[tuple[str, str], str],
) -> list[str]:
    """The table of how many items the item filter keeps for each model and dataset."""
    out = [
        "| model | cell | dataset | items | right with Full | right with No image | kept | Full read from |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, ds in sorted(keep, key=lambda c: ("ti".index(c[0]), DATASETS.index(c[1]))):
        ids = keep[(m, ds)]
        if ids is None:
            out.append(f"| {m} | {CELL[ds]} | {ds} | n/a | n/a | n/a | no Full or No-image run | |")
            continue
        F = {r["id"]: score(r) for r in runs[f"{m}-{ds}-full"]}
        B = {r["id"]: score(r) for r in runs[f"{m}-{ds}-blank"]}
        both = set(F) & set(B)
        out.append(
            f"| {m} | {CELL[ds]} | {ds} | {len(both)} | {sum(F[i] >= right_min for i in both)} | "
            f"{sum(B[i] >= right_min for i in both)} | {len(ids)} | {full_from.get((m, ds), '')} |"
        )
    shared = [
        f"{ds} {len(keep[('t', ds)] & keep[('i', ds)])}"
        for ds in DATASETS
        if keep.get(("t", ds)) is not None and keep.get(("i", ds)) is not None
    ]
    if shared:
        out += [
            "",
            "Kept for both models (the items a Thinking − Instruct comparison uses): " + ", ".join(shared) + ".",
        ]
    return out


def _unthresholded(gid: str, fmd: str, label: str) -> list[str]:
    """A gate's brief analysis without its rule and verdict lines: the quantities, not a decision."""
    lines = [ln for ln in fmd.split("\n") if not (ln.startswith(("Rule:", f"**{gid} verdict")))]
    if lines and lines[0].startswith("## "):
        lines[0] = "### " + lines[0][3:] + f", {label}"
    return lines


def _readout(
    gid: str,
    fn,
    runs_all: dict[str, Rows],
    g: dict[str, Any],
    rule: str,
    right_min: float,
    prefix: str,
    label: str,
    **kw: Any,
) -> tuple[list[str], dict[str, Any], dict[tuple[str, str], str]]:
    """Run a gate's analysis again on the items that pass one filter rule. Returns the text, the numbers and the
    runs that Full was read from."""
    runs_f, keep, full_from = filter_runs(runs_all, rule, right_min)
    out: dict[str, Any] = {
        f"{prefix}/n_items": {f"{m}-{ds}": (None if v is None else len(v)) for (m, ds), v in keep.items()}
    }
    fmd, fout = fn(runs_f, g, brief=True, **kw)
    if fout.get("gate/verdict") == "incomplete":
        out[f"{prefix}/status"] = "incomplete"
        return (
            [
                "",
                f"Not computed on the kept items ({label}): no Full or No-image run, or no kept item, for "
                + ", ".join(fout.get("gate/missing") or [])
                + ".",
            ],
            out,
            full_from,
        )
    out[f"{prefix}/status"] = "reported"
    out.update(
        {
            f"{prefix}/" + k[len("gate/") :]: v
            for k, v in fout.items()
            if k.startswith("gate/") and k not in ("gate/verdict", "gate/pass")
        }
    )
    return ["", *_unthresholded(gid, fmd, label)], out, full_from


def filtered_readout(gid: str, fn, runs: dict[str, Rows], g: dict[str, Any], **kw: Any) -> tuple[str, dict[str, Any]]:
    """The gate's quantities on the filtered items (filtered/* keys, never gate/*), with no threshold applied. When
    the quantities are differences from the full model and the full run is not a rerun, they are also computed
    on the items the blank image gets wrong (filtered_blank_wrong/*), which is an unbiased reference."""
    s = item_filter_settings(g)
    runs_all = with_all_baselines(runs, [*(g.get("baseline_runs") or []), s["source"], s["rerun_source"]])
    _, keep, full_from = filter_runs(runs_all, s["rule"], s["right_min"])
    out: dict[str, Any] = {
        "filtered/rule": s["rule"],
        "filtered/right_min": s["right_min"],
        "filtered/source": s["source"],
        "filtered/n_items": {f"{m}-{ds}": (None if v is None else len(v)) for (m, ds), v in keep.items()},
        "filtered/full_read_from": {f"{m}-{ds}": v for (m, ds), v in full_from.items()},
    }
    md = [
        "## Filtered readout: the items where the image changes the answer",
        "",
        (
            f"Added 2026-12-22 at the human's request; reported, not the gate's decision. An item is kept for a model "
            f"and dataset when it is {FILTER_RULES[s['rule']]} in that model's Full and No-image runs "
            f"(`{s['source']}`), where right means a score ≥ {s['right_min']:g}. The runs cover every item, so the rule "
            f"can change without a rerun."
        ),
        "",
        *_filter_table(runs_all, keep, s["right_min"], full_from),
    ]
    if gid == "G17":
        return "\n".join(md), out
    lines, fout, _ = _readout(gid, fn, runs_all, g, s["rule"], s["right_min"], "filtered", "on the kept items", **kw)
    md += ["", FILTER_NOTE, *lines]
    out.update(fout)
    biased = s["rule"] == "image_needed" and any(v.startswith("the run the items") for v in full_from.values())
    if gid in FULL_RELATIVE and biased:
        lines_b, fout_b, _ = _readout(
            gid,
            fn,
            runs_all,
            g,
            "blank_wrong",
            s["right_min"],
            "filtered_blank_wrong",
            "on the items the gray image gets wrong (Full not read by the rule)",
            **kw,
        )
        md += [
            "",
            (
                "Some Full runs above are the runs the items were chosen on, so the differences from Full above lean "
                "toward a loss. The same quantities on the items the gray image gets wrong, a rule that does not "
                "read Full:"
            ),
            *lines_b,
        ]
        out.update(fout_b)
    return "\n".join(md), out


# ----------------------------------------------------------------------------- scoring every run alike (F1)

_RESCORED: dict[
    str, dict[str, int]
] = {}  # run folder and its rescoring counts, filled by current_rows during one analysis


def current_rows(d: Path, rows: Rows | None = None) -> Rows:
    """A condition's rows read with the current scorer: rows scored by an older version (wherewhat_scoring's
    LAST_CHANGE) are scored again from outputs.jsonl.gz, so every condition of a gate is read alike whatever code
    scored it on the server. Without outputs.jsonl.gz the rows stay as stored, and the count says so."""
    import gzip
    import json

    from .gate_analysis import load_rows
    from .wherewhat_scoring import needs_rescoring, rescore_row

    rows = load_rows(d) if rows is None else rows
    todo = [r for r in rows if needs_rescoring(r)]
    if not todo:
        return rows
    log = _RESCORED.setdefault(str(d), {"rows": len(rows), "rescored": 0, "changed": 0, "no_outputs": 0})
    out_gz = Path(d) / "outputs.jsonl.gz"
    if not out_gz.exists():
        log["no_outputs"] = len(todo)
        return rows
    with gzip.open(out_gz, "rt") as f:
        texts = {o["id"]: o["text"] for o in (json.loads(l) for l in f if l.strip())}
    new = []
    for r in rows:
        if needs_rescoring(r) and r["id"] in texts:
            r2 = rescore_row(r, texts[r["id"]])
            log["rescored"] += 1
            log["changed"] += int(abs(float(r2["score"]) - float(r.get("score") or 0)) > 1e-9)
            new.append(r2)
        else:
            log["no_outputs"] += int(needs_rescoring(r))
            new.append(r)
    return new


def _rescoring_note() -> tuple[list[str], dict[str, Any]]:
    """A section that says which rows were scored again because their scorer version was old."""
    from .wherewhat_scoring import SCORER_VERSION

    if not _RESCORED:
        return [], {}
    md = [
        "## Scorer",
        "",
        (
            f"Rows scored by an older scorer version were scored again with version {SCORER_VERSION} from their outputs "
            "(eval/wherewhat_scoring.py, version history), so every condition here is read with one scorer."
        ),
        "",
        "| run | rows | scored again | score changed | no outputs (kept as stored) |",
        "|---|---|---|---|---|",
    ]
    for d, c in sorted(_RESCORED.items()):
        md.append(
            f"| `{Path(d).parent.name}/{Path(d).name}` | {c['rows']} | {c['rescored']} | {c['changed']} | "
            f"{c['no_outputs']} |"
        )
    return md, {"scorer/version": SCORER_VERSION, "scorer/rescored": {Path(d).name: c for d, c in _RESCORED.items()}}


def _as_stored(
    fn, runs: dict[str, Rows], g: dict[str, Any], out: dict[str, Any], dirs=None, **kw: Any
) -> tuple[str, dict[str, Any]]:
    """The same gate on the scores as the server stored them (scorer version 1), when version 2 changed any row. A
    different verdict is flagged: which scorer then decides is the human's call (research/decision_queue.md)."""
    if not any(c["changed"] for c in _RESCORED.values()) or out.get("gate/verdict") == "incomplete":
        return "", {}
    logged = {k: dict(v) for k, v in _RESCORED.items()}

    def stored(rows: Rows) -> Rows:
        return [
            {**r, "score": r["stored_score"], "correct": r["stored_correct"]} if "stored_score" in r else r
            for r in rows
        ]

    needed = dict(runs)
    for base in g.get("baseline_runs") or []:
        needed = with_all_baselines(needed, [base])
    old = (
        fn({k: stored(v) for k, v in needed.items()}, g, dirs=dirs, brief=True, **kw)[1]
        if fn.__name__ != "analyze_g17"
        else fn({k: stored(v) for k, v in needed.items()}, g, dirs=dirs, **kw)[1]
    )
    _RESCORED.clear()
    _RESCORED.update(logged)
    sout = {"scorer_v1/" + k[len("gate/") :]: v for k, v in old.items() if k.startswith("gate/")}
    same = old.get("gate/verdict") == out.get("gate/verdict")
    sout["scorer/verdict_depends_on_version"] = not same
    md = (
        f"\n\n**Scorer version 1 (as stored): verdict {old.get('gate/verdict')}; version 2: {out.get('gate/verdict')}.** "
        + (
            "Same decision either way."
            if same
            else "The two disagree: do not record this gate until the human picks the scorer (research/decision_queue.md)."
        )
    )
    return md, sout


def with_item_filter(gid: str | None, fn):
    """`fn`, a gate analysis, with every run read by the current scorer, followed by its filtered readout (none when
    `gid` is None). The gate's own `gate/*` values come from `fn` alone, and a failure of the readout is reported in
    it instead of stopping the gate's analysis."""

    def wrapped(runs: dict[str, Rows], g: dict[str, Any], dirs=None, **kw: Any) -> tuple[str, dict[str, Any]]:
        """Score old rows with the current scorer, run the gate's analysis and add the filtered readout."""
        _RESCORED.clear()
        runs = {k: (current_rows(dirs[k], v) if dirs and k in dirs else v) for k, v in runs.items()}
        md, out = fn(runs, g, dirs=dirs, **kw)
        v1md, v1out = _as_stored(fn, runs, g, out, dirs=dirs, **kw)
        md, out = md + v1md, {**out, **v1out}
        if gid is not None and out.get("gate/verdict") != "incomplete":
            try:
                fmd, fout = filtered_readout(gid, fn, runs, g, dirs=dirs, **kw)
            except Exception as e:  # the readout must never block the gate's analysis
                fmd = (
                    f"## Filtered readout\n\nFailed: {type(e).__name__}: {e}. The gate's analysis above is unaffected."
                )
                fout = {"filtered/error": f"{type(e).__name__}: {e}"}
            md, out = md + "\n\n" + fmd, {**out, **fout}
        smd, sout = _rescoring_note()
        _RESCORED.clear()
        return (md + "\n\n" + "\n".join(smd) if smd else md), {**out, **sout}

    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


# ----------------------------------------------------------------------------- G24 (E023): the noise floor (F3)


def rerun_noise(runs: dict[str, Rows], cond: str) -> dict[str, Any] | None:
    """How much `cond` changes when simply run again (<cond>-rerun against <cond>). sd_pts is the standard
    deviation in points of the difference of means between two such runs, band95_pts is 1.96 times that."""
    a, b = runs.get(f"{cond}-rerun"), runs.get(cond)
    if a is None or b is None:
        return None
    A, B = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    ids = sorted(set(A) & set(B))
    n = len(ids)
    if n < 2:
        return None
    d = [score(A[i]) - score(B[i]) for i in ids]
    m = mean(d)
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    sd_pts = 100 * (var / n) ** 0.5
    return {
        "n": n,
        "diff_pts": 100 * m,
        "sd_pts": sd_pts,
        "band95_pts": 1.96 * sd_pts,
        "score_changed": mean(x != 0 for x in d),
        "answer_changed": mean(str(A[i].get("extracted_answer")) != str(B[i].get("extracted_answer")) for i in ids),
    }


def analyze_g24(
    runs: dict[str, Rows], g: dict[str, Any], dirs=None, brief: bool = False, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G24 (E023): whether each threshold of the where vs what gates is larger than the noise between two runs of
    the same condition."""
    title = "G24: is each where-vs-what threshold above the run-to-run noise?"
    reruns = sorted(c[: -len("-rerun")] for c in runs if c.endswith("-rerun") and parse_condition(c))
    needed = [*reruns, *(f"{c}-rerun" for c in reruns)]
    runs, missing = with_baselines(runs, g, needed)
    if missing or not reruns:
        return _missing(title, missing or ["any <model>-<dataset>-<method>-rerun condition"])
    noise = {c: rerun_noise(runs, c) for c in reruns}
    z = float(g.get("band_z", 1.96))

    def var_of(cond: str) -> tuple[float | None, str]:
        """The noise variance (points²) a run of `cond` adds to a paired difference: half the rerun pair's."""
        if noise.get(cond):
            return noise[cond]["sd_pts"] ** 2 / 2, cond
        p = parse_condition(cond)
        full = f"{p[0]}-{p[1]}-full" if p else None
        if full and noise.get(full):
            return noise[full]["sd_pts"] ** 2 / 2, f"{full} (Full's noise stands in)"
        return None, "no rerun"

    rows, out_checks, inside = [], {}, []
    for ch in g.get("checks") or []:
        _parts, used, total = [], [], 0.0
        for a, b in ch["deltas"]:
            for c in (a, b):
                v, src = var_of(c)
                used.append(src)
                if v is None:
                    total = float("nan")
                else:
                    total += v
        band = z * total**0.5 if total == total else float("nan")
        ok = band == band and float(ch["pts"]) > band
        if not ok:
            inside.append(ch["name"])
        out_checks[ch["name"]] = {
            "pts": float(ch["pts"]),
            "band_pts": None if band != band else round(band, 1),
            "above_noise": ok,
            "noise_from": used,
        }
        rows.append(
            f"| {ch['name']} | {float(ch['pts']):g} | {_f(band)} | {'yes' if ok else 'no'} | "
            f"{', '.join(sorted(set(used)))} |"
        )
    verdict = "above_noise" if not inside else "inside_noise"
    out: dict[str, Any] = {
        "gate/noise": {c: ({k: round(v, 3) for k, v in n.items()} if n else None) for c, n in noise.items()},
        "gate/checks": out_checks,
        "gate/inside_noise": inside,
        "gate/verdict": verdict,
        "gate/pass": verdict == "above_noise",
    }
    md = [
        f"## {title}",
        "",
        (
            f"Rule: each threshold (points) must exceed the noise band of the statistic it reads, {z:g} × the standard "
            "deviation that run-to-run noise alone gives that statistic on these items. A run of a condition adds half "
            "of its rerun pair's variance to a paired difference; a condition without a rerun borrows its cell's Full. "
            "Thresholds inside the band go to the human before their gate is decided."
        ),
        "",
        "| run | n | rerun − run (pts) | sd of a paired difference (pts) | 95 % band (pts) | score changed | answer changed |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, n in noise.items():
        md.append(
            f"| {c} | {n['n']} | {_f(n['diff_pts'])} | {_f(n['sd_pts'])} | ±{_f(n['band95_pts'])} | "
            f"{_f(100 * n['score_changed'])} % | {_f(100 * n['answer_changed'])} % |"
            if n
            else f"| {c} | 0 | | | | | |"
        )
    md += [
        "",
        "| threshold | points | noise band (pts) | above the noise | noise from |",
        "|---|---|---|---|---|",
        *rows,
        "",
        f"**G24 verdict: {verdict}** ({'passes' if out['gate/pass'] else 'does not pass'}). "
        + (
            "Every threshold sits above the noise."
            if not inside
            else "Inside the noise: " + "; ".join(inside) + ". These go to the human before their gates are decided."
        ),
    ]
    if not brief:
        md += ["", *_stats_table(runs, needed)]
    return "\n".join(md), out


ANALYZERS = {
    gid: with_item_filter(gid, fn)
    for gid, fn in {
        "G17": analyze_g17,
        "G18": analyze_g18,
        "G19": analyze_g19,
        "G20": analyze_g20,
        "G21": analyze_g21,
    }.items()
}
ANALYZERS["G24"] = with_item_filter(None, analyze_g24)  # the current scorer, no filtered readout
