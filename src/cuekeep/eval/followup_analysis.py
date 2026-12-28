"""Gate analyses of the follow-ups to G14 / G15: G22 (E021, early image cutoffs and a detector window sweep) and
G23 (E022, the cutoff applied to a FastV-pruned view). Both are pre-registered in their experiment's README."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .step_signals import auroc, cluster_bootstrap

Rows = list[dict[str, Any]]


def _f(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Spearman's rank correlation, or None for fewer than three points or a constant list."""
    if len(a) < 3:
        return None
    rank = lambda v: np.argsort(np.argsort(np.asarray(v, dtype=float))).astype(float)
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- G22 (E021)


def _responses(units: Rows, sig: str, W: str, sign: float) -> list[tuple[str, float, float, float]]:
    """(problem, λ, masked response, unmasked response) for the units where window W fits."""
    out = []
    for u in units:
        v = ((u.get("windows") or {}).get(W) or {}).get("signals", {}).get(sig)
        if v is None or any(x is None for x in v):
            continue
        out.append((u["id"], float(u["frac"]), sign * (v[1] - v[0]), sign * (v[3] - v[2])))
    return out


def _auc(resp) -> float:
    return auroc([r[2] for r in resp], [r[3] for r in resp])


def analyze_g22(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G22 (E021): whether the drop in DSTP's score is larger at early image cutoffs, where more answers change."""
    from ..tracking.records import read_jsonl

    title = "G22: does DSTP's score drop follow the answer-flip rate over the image cutoff?"
    name = g.get("run", "sweep")
    units = runs.get(name)
    if not units or not dirs or name not in dirs:
        return f"## {title}\n\nIncomplete: the sweep condition has not finished.", {
            "gate/verdict": "incomplete",
            "gate/pass": False,
        }
    answers = read_jsonl(Path(dirs[name]) / "answers.jsonl")[0]
    primary, W = g["primary"], str(g["window"])
    sign = float(g["direction"][primary.split("/")[0]])
    early, late = [float(x) for x in g["early"]], [float(x) for x in g["late"]]
    resp = _responses(units, primary, W, sign)
    pools = {k: [r for r in resp if r[1] in v] for k, v in (("early", early), ("late", late))}
    flips = {
        lam: [bool(a["changed"]) for a in answers if a["frac"] == lam]
        for lam in sorted({a["frac"] for a in answers if a["frac"] is not None})
    }
    fp = {k: [x for lam in v for x in flips.get(lam, [])] for k, v in (("early", early), ("late", late))}
    out: dict[str, Any] = {
        "gate/n_early": len(pools["early"]),
        "gate/n_late": len(pools["late"]),
        "gate/window": int(W),
    }
    if min(len(pools["early"]), len(pools["late"])) < int(g.get("min_units", 60)) or not fp["early"] or not fp["late"]:
        out.update({"gate/verdict": "incomplete", "gate/pass": False})
        return (
            f"## {title}\n\nIncomplete: {len(pools['early'])} early and {len(pools['late'])} late units usable at "
            f"W = {W} (need {g.get('min_units', 60)} each)."
        ), out

    dF = mean(fp["early"]) - mean(fp["late"])
    both = pools["early"] + pools["late"]
    is_early = np.array([True] * len(pools["early"]) + [False] * len(pools["late"]))

    def delta(idx: np.ndarray) -> float:
        e = [both[i] for i in idx if is_early[i]]
        l = [both[i] for i in idx if not is_early[i]]
        return _auc(e) - _auc(l) if e and l else float("nan")

    D = _auc(pools["early"]) - _auc(pools["late"])
    lo, hi = cluster_bootstrap([r[0] for r in both], delta, int(g.get("n_boot", 2000)), int(g.get("seed", 0)))
    if dF < float(g.get("flip_gap_min", 0.10)):
        verdict = "no_gradient"
    elif D >= float(g.get("follows_min", 0.10)) and lo > 0:
        verdict = "follows"
    elif D <= -float(g.get("follows_min", 0.10)) and hi < 0:
        verdict = "opposite"
    elif abs(D) < float(g.get("flat_band", 0.05)):
        verdict = "flat"
    else:
        verdict = "unclear"
    out.update(
        {
            "gate/auroc_early": round(_auc(pools["early"]), 3),
            "gate/auroc_late": round(_auc(pools["late"]), 3),
            "gate/auroc_diff": round(D, 3),
            "gate/auroc_diff_ci": [round(lo, 3), round(hi, 3)],
            "gate/flip_early": round(mean(fp["early"]), 3),
            "gate/flip_late": round(mean(fp["late"]), 3),
            "gate/flip_gap": round(dF, 3),
            "gate/verdict": verdict,
            "gate/pass": verdict == "follows",
        }
    )

    lams = sorted({r[1] for r in resp} | set(flips))
    windows = sorted(
        {w for u in units for w in (u.get("windows") or {})}, key=lambda w: (w == "max", w if w == "max" else int(w))
    )
    md = [
        f"## {title}",
        "",
        f"Primary: {primary}, window W = {W}, response = direction × (mean over [t, t+W) − mean over [t−W, t)). AUROC "
        "= P(masked response > unmasked rerun's). Flip = the answer differs from G11's full run (E013's "
        "definition). Pools: early λ ∈ " + str(early) + ", late λ ∈ " + str(late) + ".",
        "",
        "| | early | late | early − late |",
        "|---|---|---|---|",
        f"| AUROC | {_f(out['gate/auroc_early'])} | {_f(out['gate/auroc_late'])} | {_f(D)} [{_f(lo)}, {_f(hi)}] |",
        f"| answers changed | {_f(100 * mean(fp['early']), 1)} % | {_f(100 * mean(fp['late']), 1)} % | {_f(100 * dF, 1)} pts |",
        "",
        f"**G22 verdict: {verdict}**.",
        "",
        "### AUROC by cutoff λ and window W (reported)",
        "",
        "| λ | answers changed | " + " | ".join(f"W={w}" for w in windows) + " |",
        "|---|---|" + "---|" * len(windows),
    ]
    by_lam_auc: dict[float, float] = {}
    for lam in lams:
        cells = []
        for w in windows:
            r = [x for x in _responses(units, primary, w, sign) if x[1] == lam]
            cells.append(f"{_f(_auc(r))} (n={len(r)})" if r else "n/a")
            if w == W and r:
                by_lam_auc[lam] = _auc(r)
        fl = flips.get(lam)
        md.append(f"| {lam:g} | {_f(100 * mean(fl), 1) + ' %' if fl else 'n/a'} | " + " | ".join(cells) + " |")
    shared = [l for l in sorted(by_lam_auc) if flips.get(l)]
    rho = _spearman([by_lam_auc[l] for l in shared], [mean(flips[l]) for l in shared])
    out["gate/spearman_auroc_flip"] = None if rho is None else round(rho, 3)
    md += [
        "",
        f"Spearman correlation of AUROC(λ) with the flip rate over λ (W = {W}): {_f(rho)}.",
        "",
        "### Other signals at the primary window (reported)",
        "",
        "| signal | early AUROC | late AUROC |",
        "|---|---|---|",
    ]
    sigs = sorted({s for u in units for s in ((u.get("windows") or {}).get(W) or {}).get("signals", {})})
    for s in sigs:
        r = _responses(units, s, W, float(g["direction"][s.split("/")[0]]))
        md.append(f"| {s} | {_f(_auc([x for x in r if x[1] in early]))} | {_f(_auc([x for x in r if x[1] in late]))} |")
    changed = {(a["id"], a["frac"]): bool(a["changed"]) for a in answers}
    r15 = [x for x in resp if 0 < x[1] <= 0.15]
    pos = [x[2] for x in r15 if changed.get((x[0], x[1]))]
    neg = [x[2] for x in r15 if not changed.get((x[0], x[1]))]
    out["gate/auroc_flipped_vs_not_early"] = None if not pos or not neg else round(auroc(pos, neg), 3)
    md += [
        "",
        (
            "Per trace (λ ≤ 0.15): does the masked trace's response separate flipped answers from unflipped ones? "
            f"AUROC {_f(out['gate/auroc_flipped_vs_not_early'])} (flipped n = {len(pos)}, unflipped n = {len(neg)})."
        ),
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G23 (E022)


def analyze_g23(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """Is a late look at the image needed more when the first look was pruned (FastV from the start)?"""
    from ..tracking import resolve_path
    from .gate_analysis import load_rows, same_answer

    title = "G23: does a late look at the image matter more after a pruned first look?"
    base = resolve_path(g["baseline_runs"])
    runs = {k.split("/")[-1]: v for k, v in runs.items()}
    fracs = {float(k): v for k, v in g["by_frac"].items()}  # λ -> E022 condition
    img = {float(k): v for k, v in g["img_by_frac"].items()}  # λ -> E013 condition
    decide = float(g["decide_frac"])
    need_base = [g["rerun_fastv"], g["rerun_full"], *img.values()]
    missing = [c for c in fracs.values() if c not in runs] + [
        c for c in need_base if not (base / c / "results.jsonl").exists()
    ]
    if missing:
        return f"## {title}\n\nIncomplete: missing {', '.join(missing)}.", {
            "gate/verdict": "incomplete",
            "gate/pass": False,
            "gate/missing": missing,
        }
    B = {c: {r["id"]: r for r in load_rows(base / c)} for c in need_base}
    E = {lam: {r["id"]: r for r in runs[c]} for lam, c in fracs.items()}
    tol = float(g.get("numeric_rel_tol", 0.01))

    def changed(row, ref) -> float:
        return float(bool(row["hit_cap"]) or not same_answer(row.get("extracted_answer"), ref, tol))

    ids = sorted(set.intersection(*[set(v) for v in E.values()], *[set(v) for v in B.values()]))
    ref_fv = {i: E[decide][i]["ref_answer"] for i in ids}  # G11's FastV answer
    noise_fv = [changed(B[g["rerun_fastv"]][i], ref_fv[i]) for i in ids]
    noise_full = [changed(B[g["rerun_full"]][i], B[g["rerun_full"]][i]["ref_answer"]) for i in ids]
    per = {}
    for lam in sorted(fracs):
        fv = [changed(E[lam][i], ref_fv[i]) for i in ids]
        im = [changed(B[img[lam]][i], B[img[lam]][i]["ref_answer"]) for i in ids] if lam in img else None
        per[lam] = (fv, im)
    fv, im = per[decide]
    d = np.array([(a - n) - (b - m) for a, n, b, m in zip(fv, noise_fv, im, noise_full)])
    rng = np.random.default_rng(int(g.get("seed", 0)))
    boots = d[rng.integers(0, len(d), size=(int(g.get("n_boot", 10000)), len(d)))].mean(1)
    D, lo, hi = float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    min_pts = float(g.get("diff_min_pts", 10)) / 100
    verdict = "recovery" if D >= min_pts and lo > 0 else "opposite" if D <= -min_pts and hi < 0 else "unresolved"
    out: dict[str, Any] = {
        "gate/n": len(ids),
        "gate/noise_fastv": round(100 * mean(noise_fv), 1),
        "gate/noise_full": round(100 * mean(noise_full), 1),
        "gate/D_pts": round(100 * D, 1),
        "gate/D_ci_pts": [round(100 * lo, 1), round(100 * hi, 1)],
        "gate/verdict": verdict,
        "gate/pass": verdict == "recovery",
    }
    md = [
        f"## {title}",
        "",
        (
            f'Items: {len(ids)} problems where G11\'s full and FastV runs both finished. "Changed": the answer differs from '
            "the same method's unmasked G11 answer, or the trace hit the cap. Noise: E013's unmasked reruns "
            f"(FastV {out['gate/noise_fastv']} %, full image {out['gate/noise_full']} %)."
        ),
        "",
        "| image hidden from λ·T | changed, pruned view (FastV) | changed, full view (E013) | net of noise: FastV | net: full |",
        "|---|---|---|---|---|",
    ]
    for lam, (a, b) in per.items():
        md.append(
            f"| {lam:g} | {100 * mean(a):.1f} % | {'n/a' if b is None else f'{100 * mean(b):.1f} %'} | "
            f"{100 * (mean(a) - mean(noise_fv)):+.1f} | "
            f"{'n/a' if b is None else f'{100 * (mean(b) - mean(noise_full)):+.1f}'} |"
        )
    md += [
        "",
        (
            f"D at λ = {decide:g} (FastV's net change minus the full view's): {out['gate/D_pts']:+.1f} pts "
            f"[{out['gate/D_ci_pts'][0]:+.1f}, {out['gate/D_ci_pts'][1]:+.1f}]."
        ),
        "",
        f"**G23 verdict: {verdict}**. "
        + {
            "recovery": "A late look matters more after a pruned first look: looking back repairs it.",
            "opposite": "A late look matters less after a pruned view.",
            "unresolved": "No difference this sample can resolve (the interval is about ±18 points).",
        }[verdict],
    ]
    return "\n".join(md), out


ANALYZERS = {"G22": analyze_g22, "G23": analyze_g23}
