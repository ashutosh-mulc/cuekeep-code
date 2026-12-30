"""Gate verdicts computed from the condition runs (`./ck analyze`).

Each gate reads the finished run of every condition it needs (runs/<E###>/<condition>/, or the folders given
with --runs), pairs their rows by item id and returns (markdown, summary). The summary holds the gate/* values
that decide the gate. The thresholds come from the gate block of the experiment's config and were
pre-registered in its README."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from .gate_stats import discordant, fmt_ci, fmt_pct, paired_diff, wilson
from .mathverse_scoring import rescore_rows

Rows = list[dict[str, Any]]


def _r(x: float) -> float:
    """Round before comparing with a threshold, so exact boundaries (e.g. 15 points = 15/100) are not
    decided by floating-point error (0.15 * 100 = 15.000000000000002)."""
    return round(float(x), 9)


def _known_rate(rows: Rows, key: str) -> float | None:
    """The share of rows where `key` is true, counting only rows where it is not None. None if it never is."""
    known = [r for r in rows if r.get(key) is not None]
    return sum(bool(r[key]) for r in known) / len(known) if known else None


def _pct_or_dash(p: float | None) -> str:
    return "—" if p is None else fmt_pct(p)


# ----------------------------------------------------------------------------- loading


def load_rows(run_dir: Path) -> Rows:
    """The rows of one run. MathVerse rows are judged again by the current scorer (see rescore_rows)."""
    rows = [json.loads(l) for l in (Path(run_dir) / "results.jsonl").read_text().splitlines() if l.strip()]
    return rescore_rows(Path(run_dir), rows)


def run_key(run_dir: Path, model_id: str | None = None) -> str | None:
    """'<arm>/<condition>' for MathVerse arms, else '<condition>'. None if the run is not a finished condition
    run, or (when `model_id` is given) was made with another model, e.g. the tiny test model."""
    d = Path(run_dir)
    meta, rc, res = d / "meta.json", d / "run_config.json", d / "results.jsonl"
    if not (meta.exists() and rc.exists() and res.exists()):
        return None
    if json.loads(meta.read_text()).get("status") != "ok":
        return None
    rcj = json.loads(rc.read_text())
    if model_id is not None and rcj.get("model_id") != model_id:
        return None
    name = rcj["condition"]["name"]
    first = next((json.loads(l) for l in res.read_text().splitlines() if l.strip()), {})
    return f"{first['arm']}/{name}" if first.get("arm") else name


_STAMPED = re.compile(r"^\d{8}-\d{6}")


def is_named_run(d: Path) -> bool:
    """A condition folder made by `./ck run` (runs/<E###>/<condition>/): not timestamped (older runs), not
    `analysis`, not `_launch` or other `_` folders, not a folder moved aside by --fresh (`<name>.old-<time>`)."""
    n = Path(d).name
    return (
        Path(d).is_dir()
        and not _STAMPED.match(n)
        and not n.startswith(("_", "."))
        and n != "analysis"
        and ".old-" not in n
    )


def find_named_runs(exp_runs: Path) -> tuple[dict[str, Path], list[Path]]:
    """(finished runs by key, unfinished run folders) among the named condition folders of an experiment."""
    found: dict[str, Path] = {}
    unfinished: list[Path] = []
    if not Path(exp_runs).exists():
        return found, unfinished
    for d in sorted(p for p in Path(exp_runs).iterdir() if is_named_run(p)):
        k = run_key(d)
        if k is None:
            unfinished.append(d)
        else:
            found[k] = d
    return found, unfinished


def find_runs(exp_runs: Path, explicit: Iterable[str] | None = None, model_id: str | None = None) -> dict[str, Path]:
    """Latest finished run per key (directory names start with a timestamp, so they sort by time). Without
    `explicit`, only runs made with `model_id` count (the integration tests also write into runs/)."""
    dirs = [Path(p) for p in explicit] if explicit else sorted(p for p in Path(exp_runs).iterdir() if p.is_dir())
    out: dict[str, Path] = {}
    for d in dirs:
        k = run_key(d, None if explicit else model_id)
        if k is not None:
            out[k] = d  # later directories overwrite earlier ones
    return out


def _norm(v: Any) -> str | None:
    return None if v is None else str(v).strip().lower()


def cond_stats(rows: Rows) -> dict[str, Any]:
    """One condition's accuracy with its Wilson interval, cap hits, closed thinking, trace length and visible share
    of the image."""
    n = len(rows)
    k = sum(bool(r["correct"]) for r in rows)
    lo, hi = wilson(k, n)
    toks = [r["output_tokens"] for r in rows]
    return {
        "n": n,
        "acc": k / n if n else float("nan"),
        "lo": lo,
        "hi": hi,
        "hit_cap": sum(r["hit_cap"] for r in rows) / n if n else float("nan"),
        "think_closed": (
            sum(bool(r["think_closed"]) for r in rows if r.get("think_closed") is not None)
            / max(1, sum(r.get("think_closed") is not None for r in rows))
            if any(r.get("think_closed") is not None for r in rows)
            else float("nan")
        ),
        "mean_tokens": sum(toks) / n if n else float("nan"),
        "median_tokens": median(toks) if toks else float("nan"),
        "visible": sum(r["visible_visual_frac"] for r in rows) / n if n else float("nan"),
    }


def _by_id(rows: Rows) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in rows}


def _paired(a: Rows, b: Rows) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    ia, ib = _by_id(a), _by_id(b)
    ids = [i for i in ia if i in ib]
    return [ia[i] for i in ids], [ib[i] for i in ids], len(set(ia) ^ set(ib))


def _cond_table(title: str, runs: dict[str, Rows], order: Sequence[str], ref: str) -> tuple[str, dict[str, Any]]:
    """The markdown table of the conditions, each compared with `ref` item by item, and the numbers behind it."""
    lines = [
        f"### {title}",
        "",
        "| condition | n | accuracy % [95% CI] | Δ vs "
        + ref
        + " (pts) [95% CI] | only "
        + ref
        + " / only cond | McNemar p "
        "| hit cap % | </think> % | mean / median tokens | visible visual frac |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    stats: dict[str, Any] = {}
    for c in order:
        if c not in runs:
            lines.append(f"| {c} | missing | | | | | | | | |")
            continue
        s = cond_stats(runs[c])
        stats[c] = s
        delta = disc = p = ""
        if c != ref and ref in runs:
            x, y, mismatch = _paired(runs[c], runs[ref])
            d = paired_diff([r["correct"] for r in x], [r["correct"] for r in y])
            dc = discordant([r["correct"] for r in y], [r["correct"] for r in x])
            delta = f"{100 * d['diff']:+.1f} {fmt_ci(d['lo'], d['hi'])}" + (
                f" ({mismatch} unpaired)" if mismatch else ""
            )
            disc, p = f"{dc['only_a']} / {dc['only_b']}", f"{dc['mcnemar_p']:.3g}"
            s["delta_vs_ref"] = d
        lines.append(
            f"| {c} | {s['n']} | {fmt_pct(s['acc'])} {fmt_ci(s['lo'], s['hi'])} | {delta} | {disc} | {p} "
            f"| {fmt_pct(s['hit_cap'])} | {fmt_pct(s['think_closed'])} | {s['mean_tokens']:.0f} / {s['median_tokens']:.0f} "
            f"| {s['visible']:.3f} |"
        )
    return "\n".join(lines) + "\n", stats


# ----------------------------------------------------------------------------- G11: no-image control


def analyze_g11(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
    """G11 (E010): whether FastV does much better than a blank image on MathVerse, which shows that the benchmark
    needs the image."""
    conds = g["conditions"]  # role -> condition name: full, fastv, dstp, blank
    arms = g.get("arms", [g["deciding_arm"]])
    md = ["## G11: does MathVerse need the image? (plan gate 1)", ""]
    out: dict[str, Any] = {}
    max_cap = 0.0
    for arm in arms:
        arm_runs = {k.split("/", 1)[1]: v for k, v in runs.items() if k.startswith(arm + "/")}
        tab, stats = _cond_table(
            f"Arm {arm}" + (" (deciding)" if arm == g["deciding_arm"] else " (reported)"),
            arm_runs,
            [conds[r] for r in ("full", "fastv", "dstp", "blank")],
            conds["full"],
        )
        md.append(tab)
        for c, s in stats.items():
            out[f"{arm}/{c}/accuracy"] = s["acc"]
            out[f"{arm}/{c}/hit_cap_rate"] = s["hit_cap"]
            out[f"{arm}/{c}/mean_output_tokens"] = s["mean_tokens"]
            max_cap = max(max_cap, s["hit_cap"])
    arm = g["deciding_arm"]
    fastv, blank = runs.get(f"{arm}/{conds['fastv']}"), runs.get(f"{arm}/{conds['blank']}")
    present = all(f"{arm}/{conds[r]}" in runs for r in ("full", "fastv", "dstp", "blank"))
    out["gate/c0_all_conditions_present"] = present
    out["gate/max_hit_cap_rate"] = max_cap
    out["gate/flag_truncation"] = max_cap > g["max_hit_cap_rate"]
    if not (fastv and blank):
        out.update({"gate/verdict": "incomplete", "gate/pass": False})
        md.append("**Verdict: incomplete** (the deciding arm needs the fastv and blank runs).")
        return "\n".join(md), out
    x, y, mismatch = _paired(fastv, blank)
    d = paired_diff([r["correct"] for r in x], [r["correct"] for r in y])  # FastV minus blank
    gap = _r(100 * d["diff"])
    out.update(
        {
            "gate/fastv_minus_blank_points": gap,
            "gate/fastv_minus_blank_ci": [100 * d["lo"], 100 * d["hi"]],
            "gate/unpaired_items": mismatch,
        }
    )
    if gap <= g["priors_margin_points"]:
        verdict = "priors"  # the blank image is within 5 points of FastV, so this benchmark mostly tests guessing for this model
    elif gap >= g["image_matters_points"]:
        verdict = "image_matters"
    else:
        verdict = "inconclusive"
    out["gate/verdict"] = verdict
    out["gate/pass"] = verdict == "image_matters" and present
    md += [
        f"**Deciding arm {arm}:** FastV − blank = {gap:+.1f} points {fmt_ci(d['lo'], d['hi'])} over {d['n']} paired items.",
        (
            f"Rule (pre-registered): ≤ {g['priors_margin_points']} → priors; ≥ {g['image_matters_points']} → image matters; "
            f"in between → inconclusive. **Verdict: {verdict}.**"
        ),
        f"Truncation: max hit-cap rate {100 * max_cap:.1f} % "
        + (
            f"(above {100 * g['max_hit_cap_rate']:g} %: flag before further gates)."
            if out["gate/flag_truncation"]
            else f"(within the {100 * g['max_hit_cap_rate']:g} % limit)."
        ),
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G12: counterfactual pairs


def _pairs(rows: Rows) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["pair_id"], {})[r["role"]] = r
    return {k: v for k, v in out.items() if "orig" in v and "edit" in v}


def pair_metrics(pr: dict[str, dict[str, Any]]) -> dict[str, float]:
    o, e = pr["orig"], pr["edit"]
    po, pe = _norm(o["extracted_answer"]), _norm(e["extracted_answer"])
    return {
        "single": (o["correct"] + e["correct"]) / 2,
        "pair": float(o["correct"] and e["correct"]),
        "collapse": float(po is not None and po == pe and (o["correct"] or e["correct"])),
        "any_right": float(o["correct"] or e["correct"]),
    }


def analyze_g12(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
    """G12 (E011): whether pruning loses the edited detail on chart pairs while accuracy on single images looks
    fine."""
    full_name = g["full"]
    pruned = [c for c in g["pruned"] if c in runs]
    md = [
        "## G12: does pruning lose the evidence when accuracy looks fine? (plan gate 2)",
        "",
        (
            "| condition | pairs | single-image acc % [CI] | pair acc % [CI] | collapse % [CI] | collapse given ≥ 1 right % "
            "| hit cap % | mean tokens | visible visual frac | keep ratio |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    out: dict[str, Any] = {}
    P = {c: _pairs(rows) for c, rows in runs.items()}
    for c in [full_name] + pruned:
        if c not in P:
            md.append(f"| {c} | missing | | | | | | | | |")
            continue
        ms = [pair_metrics(v) for v in P[c].values()]
        n = len(ms)
        rows = runs[c]
        k_img = sum(r["correct"] for r in rows)
        k_pair = int(sum(m["pair"] for m in ms))
        k_col = int(sum(m["collapse"] for m in ms))
        any_r = sum(m["any_right"] for m in ms)
        st = cond_stats(rows)
        kr = rows[0].get("keep_ratio") if rows else None
        md.append(
            f"| {c} | {n} | {fmt_pct(k_img / len(rows))} {fmt_ci(*wilson(k_img, len(rows)))} "
            f"| {fmt_pct(k_pair / n)} {fmt_ci(*wilson(k_pair, n))} | {fmt_pct(k_col / n)} {fmt_ci(*wilson(k_col, n))} "
            f"| {fmt_pct(k_col / any_r) if any_r else 'n/a'} | {fmt_pct(st['hit_cap'])} | {st['mean_tokens']:.0f} "
            f"| {st['visible']:.3f} | {kr if kr is not None else ''} |"
        )
        out[f"{c}/single_acc"], out[f"{c}/pair_acc"], out[f"{c}/collapse_rate"] = (
            k_img / len(rows),
            k_pair / n,
            k_col / n,
        )
        out[f"{c}/hit_cap_rate"], out[f"{c}/mean_visible_visual_frac"] = st["hit_cap"], st["visible"]
    md.append("")
    if full_name not in P or not pruned:
        out.update({"gate/verdict": "incomplete", "gate/pass": False})
        md.append("**Verdict: incomplete** (needs the full run and at least one pruned condition).")
        return "\n".join(md), out
    md += [
        "Paired over pairs, against full (points, bootstrap 95 % CI): drop = full − condition, rise = condition − full.",
        "",
        "| condition | single drop | pair drop | collapse rise | c1 single ≤ "
        + str(g["single_within_points"])
        + " | c2 pair ≥ "
        + str(g["pair_drop_points"])
        + " | c3 collapse ≥ "
        + str(g["collapse_rise_points"])
        + " |",
        "|---|---|---|---|---|---|---|",
    ]
    hidden, gaps = [], []
    for c in pruned:
        ids = [i for i in P[full_name] if i in P[c]]
        mf = [pair_metrics(P[full_name][i]) for i in ids]
        mc = [pair_metrics(P[c][i]) for i in ids]
        ds = paired_diff([m["single"] for m in mf], [m["single"] for m in mc])
        dp = paired_diff([m["pair"] for m in mf], [m["pair"] for m in mc])
        dcol = paired_diff([m["collapse"] for m in mc], [m["collapse"] for m in mf])
        c1 = _r(100 * ds["diff"]) <= g["single_within_points"]
        c2 = _r(100 * dp["diff"]) >= g["pair_drop_points"]
        c3 = _r(100 * dcol["diff"]) >= g["collapse_rise_points"]
        out.update(
            {
                f"gate/{c}/single_drop_points": 100 * ds["diff"],
                f"gate/{c}/pair_drop_points": 100 * dp["diff"],
                f"gate/{c}/collapse_rise_points": 100 * dcol["diff"],
                f"gate/{c}/c1": c1,
                f"gate/{c}/c2": c2,
                f"gate/{c}/c3": c3,
            }
        )
        if c1 and (c2 or c3):
            hidden.append(c)
        if c2 or c3:
            gaps.append(c)
        md.append(
            f"| {c} | {100 * ds['diff']:+.1f} {fmt_ci(ds['lo'], ds['hi'])} | {100 * dp['diff']:+.1f} "
            f"{fmt_ci(dp['lo'], dp['hi'])} | {100 * dcol['diff']:+.1f} {fmt_ci(dcol['lo'], dcol['hi'])} "
            f"| {c1} | {c2} | {c3} |"
        )
    verdict = "hidden_failure" if hidden else ("uniform_damage" if gaps else "no_gap")
    out.update(
        {
            "gate/hidden_failure_conditions": hidden,
            "gate/gap_conditions": gaps,
            "gate/verdict": verdict,
            "gate/pass": bool(gaps),
        }
    )
    md += [
        "",
        (
            f"**Verdict: {verdict}.** Problem confirmed (c1 and (c2 or c3)) for: {hidden or 'none'}. "
            f"Pair or collapse gap (unlocks G13): {gaps or 'none'}."
        ),
    ]
    d_name, m_name = g.get("dstp"), g.get("fastv_matched")
    if d_name in P and m_name in P:
        ids = [i for i in P[d_name] if i in P[m_name]]
        a = [pair_metrics(P[d_name][i]) for i in ids]
        b = [pair_metrics(P[m_name][i]) for i in ids]
        ds = paired_diff([m["single"] for m in a], [m["single"] for m in b])
        dp = paired_diff([m["pair"] for m in a], [m["pair"] for m in b])
        budget = ds["lo"] <= 0 <= ds["hi"]
        out.update(
            {
                "gate/dstp_minus_matched_single_points": 100 * ds["diff"],
                "gate/dstp_minus_matched_pair_points": 100 * dp["diff"],
                "gate/dstp_gain_is_budget": budget,
            }
        )
        md.append(
            f"DSTP − budget-matched FastV: single {100 * ds['diff']:+.1f} {fmt_ci(ds['lo'], ds['hi'])}, pair "
            f"{100 * dp['diff']:+.1f} {fmt_ci(dp['lo'], dp['hi'])}. "
            + (
                "The CI includes 0: DSTP's gain is explained by its larger budget."
                if budget
                else "The CI excludes 0: the trigger matters beyond the budget."
            )
        )
    examples = []
    for c in pruned:
        for pid in P[full_name]:
            if pid in P[c] and pair_metrics(P[full_name][pid])["pair"] and pair_metrics(P[c][pid])["collapse"]:
                o, e = P[c][pid]["orig"], P[c][pid]["edit"]
                examples.append(
                    f"- {c} · {pid}: gold {o['gold']} → {e['gold']}; answered "
                    f"{o['extracted_answer']!r} / {e['extracted_answer']!r} (full: both right)"
                )
    if examples:
        md += ["", "Collapses where full was right on both images (first 12):", *examples[:12]]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G13: evidence-mask timing


def analyze_g13(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
    """G13 (E012): how often the answer changes when the key region is hidden from different points of the trace,
    compared with a random region."""
    md = [
        "## G13: when does the trace depend on the key region? (plan gate 3)",
        "",
        "Answer changed = extracted answer differs from the G12 full run on the same image.",
        "",
        "| condition | region | mask from | n | answer changed % [95% CI] | prefix intact % | hit cap % | mean tokens |",
        "|---|---|---|---|---|---|---|---|",
    ]
    out: dict[str, Any] = {}
    rates: dict[tuple[str, float], dict[str, Any]] = {}
    for c, rows in sorted(runs.items()):
        if not rows or rows[0].get("kind") != "region_mask":
            continue
        reg, frac = rows[0]["region"], float(rows[0]["mask_from_frac"])
        ch = [float(_norm(r["extracted_answer"]) != _norm(r["ref_answer"])) for r in rows]
        k, n = int(sum(ch)), len(ch)
        st = cond_stats(rows)
        pm = _known_rate(rows, "prefix_match")
        rates[(reg, frac)] = {"rate": k / n, "by_id": {r["id"]: v for r, v in zip(rows, ch)}, "name": c}
        out[f"{reg}/f{frac:g}/changed_rate"] = k / n
        out[f"{reg}/f{frac:g}/prefix_intact_rate"] = pm
        md.append(
            f"| {c} | {reg} | {frac:g} | {n} | {fmt_pct(k / n)} {fmt_ci(*wilson(k, n))} | {_pct_or_dash(pm)} "
            f"| {fmt_pct(st['hit_cap'])} | {st['mean_tokens']:.0f} |"
        )
    full = runs.get(g.get("full", "full"))
    if full:
        same = sum(_norm(r["extracted_answer"]) == _norm(r["ref_answer"]) for r in full) / len(full)
        whole = _known_rate(full, "prefix_match")
        out.update({"gate/full_rerun_same_answer_rate": same, "gate/full_rerun_identical_trace_rate": whole})
        md += [
            "",
            f"Full rerun vs the G12 full run: same answer {fmt_pct(same)} %, identical trace {_pct_or_dash(whole)} %"
            + (" (the reference run's token ids were missing)." if whole is None else "."),
        ]
    md.append("")
    if ("key", 0.0) not in rates or ("random", 0.0) not in rates:
        out.update({"gate/verdict": "incomplete", "gate/pass": False})
        md.append("**Verdict: incomplete** (needs key and random masks from step 0).")
        return "\n".join(md), out
    md += ["Key − random (paired by item, points, bootstrap 95 % CI):", ""]
    for frac in sorted({f for (_, f) in rates}):
        if ("key", frac) in rates and ("random", frac) in rates:
            a, b = rates[("key", frac)]["by_id"], rates[("random", frac)]["by_id"]
            ids = [i for i in a if i in b]
            d = paired_diff([a[i] for i in ids], [b[i] for i in ids])
            out[f"key_minus_random/f{frac:g}"] = d["diff"]
            md.append(f"- from {frac:g}: {100 * d['diff']:+.1f} {fmt_ci(d['lo'], d['hi'])}")
    k0, r0 = _r(rates[("key", 0.0)]["rate"]), _r(rates[("random", 0.0)]["rate"])
    late = float(g["late_frac"])
    k_late = _r(rates.get(("key", late), {}).get("rate", float("nan")))
    c0 = k0 > r0
    front = k0 > g["front_early_min"] and k_late < g["front_late_max"]
    spread = k_late > g["spread_late_min"]
    verdict = "mapping_or_task_wrong" if not c0 else "front_loaded" if front else "spread" if spread else "intermediate"
    out.update(
        {
            "gate/c0_key_beats_random_at_0": c0,
            "gate/key_changed_at_0": k0,
            "gate/random_changed_at_0": r0,
            f"gate/key_changed_at_{late:g}": k_late,
            "gate/front_loaded": front,
            "gate/spread": spread,
            "gate/verdict": verdict,
            "gate/pass": c0,
        }
    )
    md += [
        "",
        (
            f"Key region from 0: {fmt_pct(k0)} % changed vs random {fmt_pct(r0)} %. Key region from {late:g}: "
            f"{fmt_pct(k_late)} %."
        ),
        (
            f"Rules (pre-registered): key ≤ random at 0 → mapping or task wrong; key at 0 > {100 * g['front_early_min']:.0f} % "
            f"and at {late:g} < {100 * g['front_late_max']:.0f} % → front-loaded; at {late:g} > {100 * g['spread_late_min']:.0f} % → "
            f"spread across the trace. **Verdict: {verdict}.**"
        ),
    ]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G14: image-cutoff timing


def same_answer(a: Any, b: Any, rel_tol: float = 0.01) -> bool:
    """True when two extracted answers are the same. Numbers may differ by rel_tol of the second one (or by
    rel_tol itself when it is below 1). Other answers must match as text. A missing answer only matches a
    missing answer."""
    if a is None or b is None:
        return a is None and b is None
    try:
        x, y = float(a), float(b)
        return abs(x - y) <= rel_tol * max(1.0, abs(y))
    except (TypeError, ValueError):
        return _norm(a) == _norm(b)


def repeated_ngram_share(tokens: Sequence[int], n: int = 8, window: int = 1000) -> float:
    """How repetitive the end of a trace is: the share of n-grams in the last `window` tokens that already appeared
    in that window. A trace stuck in a loop of period p scores about 1 - p / window, varied text scores near 0."""
    w = list(tokens[-window:])
    seen, rep, total = set(), 0, 0
    for i in range(len(w) - n + 1):
        gram = tuple(w[i : i + n])
        total += 1
        if gram in seen:
            rep += 1
        else:
            seen.add(gram)
    return rep / total if total else float("nan")


def loop_check(sources: dict[str, Path], g: dict[str, Any]) -> tuple[list[str], dict[str, Any], list[dict[str, Any]]]:
    """The repetition score of every trace that hit the cap, per run, with finished traces of the same length for
    reference. Needs tokens.jsonl.gz. The texts are optional."""
    from ..tracking.records import read_jsonl_gz

    n, win, cut = int(g.get("loop_ngram", 8)), int(g.get("loop_window", 1000)), float(g.get("loop_share_min", 0.5))
    md = [
        f"### Loop check: capped traces (repeated {n}-grams in the last {win:,} tokens; loop if ≥ {cut:.0%})",
        "",
        "| run | traces | hit cap | loops (share ≥ cut) | median share, capped | median share, finished ≥ window |",
        "|---|---|---|---|---|---|",
    ]
    out: dict[str, Any] = {}
    details: list[dict[str, Any]] = []
    missing: list[str] = []
    for label, d in sources.items():
        tok_file = Path(d) / "tokens.jsonl.gz"
        if not (Path(d) / "results.jsonl").exists() or not tok_file.exists():
            missing.append(label)
            md.append(f"| {label} | no saved token ids ({d}) | | | | |")
            continue
        rows = {r["id"]: r for r in load_rows(Path(d))}
        toks = {t["id"]: t["tokens"] for t in read_jsonl_gz(tok_file)[0]}
        texts = {}
        if (Path(d) / "outputs.jsonl.gz").exists():
            texts = {t["id"]: t["text"] for t in read_jsonl_gz(Path(d) / "outputs.jsonl.gz")[0]}
        capped, finished = [], []
        for i, r in rows.items():
            if i not in toks:
                continue
            share = repeated_ngram_share(toks[i], n, win)
            if r["hit_cap"]:
                capped.append(share)
                details.append(
                    {
                        "run": label,
                        "id": i,
                        "share": round(share, 4),
                        "loop": share >= cut,
                        "output_tokens": r["output_tokens"],
                        "correct": r.get("correct"),
                        **(
                            {"forced_answer": r.get("forced_answer"), "forced_correct": r.get("forced_correct")}
                            if r.get("forced")
                            else {}
                        ),
                        "tail": texts.get(i, "")[-300:],
                    }
                )
            elif len(toks[i]) >= win:
                finished.append(share)
        k = sum(x >= cut for x in capped)
        out[f"loops/{label}/n_capped"] = len(capped)
        out[f"loops/{label}/n_loop"] = k
        out[f"loops/{label}/median_share_capped"] = median(capped) if capped else None
        out[f"loops/{label}/median_share_finished"] = median(finished) if finished else None
        fmt = lambda v: f"{v:.2f}" if v is not None else "—"
        md.append(
            f"| {label} | {len(rows)} | {len(capped)} | {k} | {fmt(median(capped) if capped else None)} "
            f"| {fmt(median(finished) if finished else None)} (n = {len(finished)}) |"
        )
    out["loops/missing_token_ids"] = missing
    if missing:
        md += ["", f"No saved token ids for: {', '.join(missing)}; those runs are not in the loop check."]
    md += ["", "Each capped trace, with the last 300 characters of its text: `analysis/loops.jsonl`.", ""]
    return md, out, details


def analyze_g14(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G14 (E013): answer changed vs G11's full answer when the whole image is hidden from f of the trace on."""
    tol = float(g.get("numeric_rel_tol", 0.01))
    by_name = {k.split("/")[-1]: v for k, v in runs.items()}
    md = [
        "## G14: when does the reasoning need the image? (MathVerse image cutoff)",
        "",
        (
            "Answer changed = the extracted answer differs from G11's full answer on the same problem (numeric "
            f"within {tol:.0%} of max(1, |G11's answer|), else the same string); a trace that hits the cap counts as "
            "changed."
        ),
        "",
        (
            "| condition | arm | mask from | n | changed % [95% CI] | changed, not capped | prefix intact % "
            "| changed, prefix intact | accuracy % | hit cap % | mean / median tokens | mask reached % |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    out: dict[str, Any] = {}

    def changed(r: dict[str, Any]) -> bool:
        return bool(r["hit_cap"]) or not same_answer(r["extracted_answer"], r.get("ref_answer"), tol)

    def rate(rows: Rows) -> tuple[int, int]:
        return sum(changed(r) for r in rows), len(rows)

    order = [
        g.get("full", "full"),
        *[c for _, c in sorted((float(f), c) for f, c in (g.get("by_frac") or {}).items())],
        g.get("vo_f0", "vo-img-f0"),
    ]
    order += sorted(c for c in by_name if c not in order)
    for c in order:
        rows = by_name.get(c)
        if not rows:
            continue
        k, n = rate(rows)
        st = cond_stats(rows)
        unc = [r for r in rows if not r["hit_cap"]]
        ku, nu = rate(unc)
        masked = rows[0].get("kind") == "region_mask"
        # prefix intact: the tokens before the mask step (for full: the whole trace) are G11's tokens
        pm = [r for r in rows if r.get("prefix_match") is not None] if masked or c == g.get("full", "full") else []
        intact = [r for r in pm if r["prefix_match"]]
        ki, ni = rate(intact)
        reached = (sum(r["output_tokens"] > r["mask_from_step"] for r in rows) / n) if masked else None
        frac = f"{float(rows[0]['mask_from_frac']):g}" if masked else "—"
        out[f"{c}/changed_rate"] = k / n
        out[f"{c}/changed_rate_not_capped"] = ku / nu if nu else None
        out[f"{c}/prefix_intact_rate"] = len(intact) / len(pm) if pm else None
        out[f"{c}/changed_rate_prefix_intact"] = ki / ni if ni else None
        out[f"{c}/hit_cap_rate"] = st["hit_cap"]
        out[f"{c}/accuracy"] = st["acc"]
        out[f"{c}/mean_output_tokens"] = st["mean_tokens"]
        out[f"{c}/median_output_tokens"] = st["median_tokens"]
        out[f"{c}/n"] = n
        md.append(
            f"| {c} | {rows[0].get('arm', '')} | {frac} | {n} | {fmt_pct(k / n)} {fmt_ci(*wilson(k, n))} "
            f"| {fmt_pct(ku / nu) if nu else '—'} ({nu}) | {fmt_pct(len(intact) / len(pm)) if pm else '—'} "
            f"| {fmt_pct(ki / ni) if ni else '—'} ({ni}) | {fmt_pct(st['acc'])} | {fmt_pct(st['hit_cap'])} "
            f"| {st['mean_tokens']:.0f} / {st['median_tokens']:.0f} "
            f"| {fmt_pct(reached) if reached is not None else '—'} |"
        )

    full = by_name.get(g.get("full", "full"))
    if full:
        noise = rate(full)[0] / len(full)
        out["gate/full_rerun_changed_rate"] = noise
        flag_above = g.get("noise_flag_above", 0.05)
        out["gate/flag_noise"] = _r(noise) > flag_above
        lim = f"{100 * flag_above:g} %"
        md += [
            "",
            f"The full rerun changes {fmt_pct(noise)} % of G11's answers: that is run-to-run noise. "
            + (
                f"**Flag: above {lim}, so a {lim} threshold is within the noise (human).**"
                if out["gate/flag_noise"]
                else f"Not above {lim}."
            ),
        ]

    by_frac = {float(f): c for f, c in (g.get("by_frac") or {}).items()}
    late = float(g["late_frac"])
    have = {f: by_name[c] for f, c in by_frac.items() if c in by_name}
    md.append("")
    if 0.0 not in have or late not in have:
        out.update({"gate/verdict": "incomplete", "gate/pass": False})
        md.append(f"**Verdict: incomplete** (needs the masks from 0 and from {late:g}).")
    else:
        f0 = _r(rate(have[0.0])[0] / len(have[0.0]))
        fl = _r(rate(have[late])[0] / len(have[late]))
        front = f0 > g["front_early_min"] and fl < g["front_late_max"]
        spread = fl > g["spread_late_min"]
        verdict = "front_loaded" if front else "spread" if spread else "intermediate"
        needs_vo = f0 < g.get("vo_followup_below", 0.20)
        out.update(
            {
                "gate/changed_at_0": f0,
                f"gate/changed_at_{late:g}": fl,
                "gate/front_loaded": front,
                "gate/spread": spread,
                "gate/verdict": verdict,
                "gate/needs_vo_f0": needs_vo,
                "gate/pass": not needs_vo,
            }
        )
        md += [
            f"Image hidden from 0: {fmt_pct(f0)} % of answers changed; from {late:g}: {fmt_pct(fl)} %.",
            (
                f"Rules (pre-registered): from 0 > {100 * g['front_early_min']:.0f} % and from {late:g} < "
                f"{100 * g['front_late_max']:.0f} % → front-loaded; from {late:g} > {100 * g['spread_late_min']:.0f} % → "
                f"spread; otherwise intermediate. **Verdict: {verdict}.**"
            ),
        ]
        vo = by_name.get(g.get("vo_f0", "vo-img-f0"))
        if needs_vo:
            md.append(
                f"From 0 changes fewer than {100 * g.get('vo_followup_below', 0.2):.0f} %: **read the Vision Only "
                "result before interpreting** (pre-registered)."
                + ("" if vo else " It has not run yet: `./ck run E013 --only vo-img-f0`.")
            )
        if vo:
            kv = rate(vo)[0] / len(vo)
            out["gate/vo_changed_at_0"] = kv
            md.append(f"Vision Only, image hidden from 0: {fmt_pct(kv)} % changed (n = {len(vo)}).")
    md.append("")

    if any("forced" in r for rows in by_name.values() for r in rows):
        fmd, fout = forced_readout(by_name, order, g, out.get("gate/verdict"), tol)
        md += fmd
        out.update(fout)

    sources: dict[str, Path] = {}
    for k, d in sorted((dirs or {}).items()):
        sources[f"E013 {k}"] = Path(d)
    for d in g.get("loop_check_runs") or []:
        from ..tracking import resolve_path

        p = resolve_path(d)
        key = run_key(p) if p.exists() else None
        sources[f"G11 {key or Path(d).name}"] = p
    if sources:
        lmd, lout, details = loop_check(sources, g)
        md += lmd
        out.update(lout)
        out["_files"] = {"loops.jsonl": "".join(json.dumps(x) + "\n" for x in details)}
        md += forced_by_loop(details, out)
    return "\n".join(md), out


def forced_readout(
    by_name: dict[str, Rows], order: Sequence[str], g: dict[str, Any], primary: str | None, tol: float
) -> tuple[list[str], dict[str, Any]]:
    """A second reading for E013 that does not decide the gate. Traces that hit the cap were closed with Qwen's
    stop phrase and then answered. Per condition it counts forced and finished answers that match or differ from
    G11's full answer, and applies the gate's rule to that reading."""
    md = [
        "### Secondary readout: forced close of capped traces (amendment 2026-12-08; not deciding)",
        "",
        (
            "Capped traces were closed with Qwen's thinking-budget phrase and answered (1,024-token budget, the "
            "condition still active). Changed (forced) = a finished trace changed, or a forced answer differs."
        ),
        "",
        (
            "| condition | finished, same | finished, changed | forced, same | forced, changed | forced parsed % "
            "| forced hit budget | forced correct | changed % (forced readout) [95% CI] |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    out: dict[str, Any] = {}

    def changed_forced(r: dict[str, Any]) -> bool:
        if not r["hit_cap"]:
            return not same_answer(r["extracted_answer"], r.get("ref_answer"), tol)
        return not (r.get("forced") and same_answer(r.get("forced_answer"), r.get("ref_answer"), tol))

    rates: dict[str, float] = {}
    for c in order:
        rows = by_name.get(c)
        if not rows:
            continue
        fin = [r for r in rows if not r["hit_cap"]]
        frc = [r for r in rows if r["hit_cap"]]
        fs = sum(same_answer(r["extracted_answer"], r.get("ref_answer"), tol) for r in fin)
        cs = sum(bool(r.get("forced")) and same_answer(r.get("forced_answer"), r.get("ref_answer"), tol) for r in frc)
        parsed = sum(bool(r.get("forced_parsed")) for r in frc)
        hit = sum(bool(r.get("forced_hit_budget")) for r in frc)
        right = sum(bool(r.get("forced_correct")) for r in frc)
        k = sum(changed_forced(r) for r in rows)
        n = len(rows)
        rates[c] = k / n
        out.update(
            {
                f"forced/{c}/finished_same": fs,
                f"forced/{c}/finished_changed": len(fin) - fs,
                f"forced/{c}/forced_same": cs,
                f"forced/{c}/forced_changed": len(frc) - cs,
                f"forced/{c}/parsed_rate": parsed / len(frc) if frc else None,
                f"forced/{c}/forced_correct": right,
                f"forced/{c}/changed_rate": k / n,
            }
        )
        md.append(
            f"| {c} | {fs} | {len(fin) - fs} | {cs} | {len(frc) - cs} "
            f"| {fmt_pct(parsed / len(frc)) if frc else '—'} | {hit} / {len(frc)} | {right} / {len(frc)} "
            f"| {fmt_pct(k / n)} {fmt_ci(*wilson(k, n))} |"
        )
    by_frac = {float(f): c for f, c in (g.get("by_frac") or {}).items()}
    late = float(g["late_frac"])
    md.append("")
    if by_frac.get(0.0) in rates and by_frac.get(late) in rates:
        f0, fl = _r(rates[by_frac[0.0]]), _r(rates[by_frac[late]])
        front = f0 > g["front_early_min"] and fl < g["front_late_max"]
        spread = fl > g["spread_late_min"]
        verdict = "front_loaded" if front else "spread" if spread else "intermediate"
        out.update({"forced/changed_at_0": f0, f"forced/changed_at_{late:g}": fl, "forced/verdict": verdict})
        md.append(
            f"Same rule on the forced readout: from 0 {fmt_pct(f0)} %, from {late:g} {fmt_pct(fl)} % → "
            f"**{verdict}** (primary: {primary})."
        )
        if primary == "spread" and verdict == "front_loaded":
            out["forced/reading"] = "late_dependence_is_failure_to_conclude"
            md.append("Pre-registered reading: late dependence shows as failure to conclude, not as a changed answer.")
    md += [
        (
            "Forced answers come from traces that did not choose to stop, so their accuracy is a lower bound; they "
            "are compared with full's answer."
        ),
        "",
    ]
    return md, out


def forced_by_loop(details: list[dict[str, Any]], out: dict[str, Any]) -> list[str]:
    """Capped traces of this experiment by loop label, with how often the forced answer is right (Q20)."""
    groups: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for x in details:
        if "forced_correct" in x:
            groups.setdefault((x["run"], x["loop"]), []).append(x)
    if not groups:
        return []
    md = [
        "### Capped traces: forced answers by loop label",
        "",
        "| run | loop label | capped | forced answer correct |",
        "|---|---|---|---|",
    ]
    for (run, loop), xs in sorted(groups.items()):
        k = sum(bool(x["forced_correct"]) for x in xs)
        lab = "loop" if loop else "ongoing"
        out[f"loops/{run}/{lab}/forced_correct"] = k
        out[f"loops/{run}/{lab}/n"] = len(xs)
        md.append(f"| {run} | {lab} | {len(xs)} | {k} ({fmt_pct(k / len(xs))} %) |")
    return md + [""]


# ----------------------------------------------------------------------------- G15: DSTP's detector under evidence removal


def g15_verdict(a: float, lo: float, hi: float, g: dict[str, Any]) -> str:
    """The pre-registered rule for one signal: how well it separates the masked from the unmasked response
    (AUROC), and the confidence interval of the paired difference of means (masked minus unmasked)."""
    if a != a:
        return "incomplete"
    a = _r(a)
    if a >= g["reacts_auroc_min"] and lo > 0:
        return "reacts"
    if a <= g["opposite_auroc_max"] and hi < 0:
        return "reacts_opposite"
    if _r(abs(a - 0.5)) < g["no_reaction_band"]:
        return "no_reaction"
    return "weak"


def _signal_order(name: str) -> tuple[int, int]:
    kind, _, layer = name.partition("/")
    return ({"rvis_cos": 0, "key_mass": 1, "entropy": 2}.get(kind, 3), int(layer) if layer.isdigit() else 0)


def _fmt(x: float | None, nd: int = 3) -> str:
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def analyze_g15(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G15 (E014): does DSTP's detection score react within a trace when the image is hidden? Each unit is one
    problem at one mask fraction. It compares the masked trace with E013's unmasked rerun at the same step."""
    import numpy as np

    from .step_signals import auroc, cluster_bootstrap

    name = g.get("run", "summary")
    rows = runs.get(name, [])
    units = [r for r in rows if r.get("eligible")]
    primary, dirn = g["primary"], g["direction"]
    n_boot, seed = int(g.get("n_boot", 2000)), int(g.get("seed", 0))
    st = units[0] if units else {}  # the summariser's settings, stored on every unit row
    w, tau, L = st.get("window"), st.get("tau"), st.get("dstp_window")
    out: dict[str, Any] = {
        "gate/n_units": len(units),
        "gate/n_problems": len({u["id"] for u in units}),
        "gate/units_not_used": dict(sorted(Counter(str(r.get("why")) for r in rows if not r.get("eligible")).items())),
    }
    md = [
        "## G15: does DSTP's detection score react when the image is hidden? (E013's step logs)",
        "",
        (
            f"Unit = one problem at one mask fraction (0.25, 0.5, 0.75): the trace with the image hidden from step t, "
            f"and E013's unmasked rerun (`full`) at the same t. Response = direction × (mean over [t, t+{w}) − mean "
            f"over [t−{w}, t)), within each trace; direction −1 for the RVIS score (DSTP fires when it falls), +1 for "
            "the attention mass on the image and for entropy. AUROC = P(masked response > unmasked response) over all "
            f"pairs of units; CIs resample problems ({n_boot:,} times)."
        ),
        "",
        f"Units used: {len(units)} on {out['gate/n_problems']} problems; not used: "
        + (", ".join(f"{k} {v}" for k, v in out["gate/units_not_used"].items()) or "none")
        + ".",
        "",
        "| signal | n | AUROC [95% CI] | mean response, masked | unmasked | paired difference [95% CI] | reading |",
        "|---|---|---|---|---|---|---|",
    ]

    def side(u, sig, which):
        d = u["signals"][sig][which]
        return None if d.get("before") is None or d.get("after") is None else d["after"] - d["before"]

    per: dict[str, dict[str, Any]] = {}
    sigs = sorted({s for u in units for s in u["signals"]}, key=_signal_order)
    for sig in sigs:
        sgn = float(dirn[sig.split("/")[0]])
        us = [
            u
            for u in units
            if sig in u["signals"] and side(u, sig, "mask") is not None and side(u, sig, "null") is not None
        ]
        if not us:
            continue
        rm = np.array([sgn * side(u, sig, "mask") for u in us])
        rn = np.array([sgn * side(u, sig, "null") for u in us])
        cl = [u["id"] for u in us]
        a = auroc(rm, rn)
        a_lo, a_hi = cluster_bootstrap(cl, lambda ix: auroc(rm[ix], rn[ix]), n_boot, seed)
        e_lo, e_hi = cluster_bootstrap(cl, lambda ix: float((rm[ix] - rn[ix]).mean()), n_boot, seed)
        v = g15_verdict(a, e_lo, e_hi, g)
        per[sig] = {
            "n": len(us),
            "auroc": a,
            "auroc_ci": [a_lo, a_hi],
            "mean_masked": float(rm.mean()),
            "mean_null": float(rn.mean()),
            "effect": float((rm - rn).mean()),
            "effect_ci": [e_lo, e_hi],
            "reading": v,
            "units": us,
            "rm": rm,
            "rn": rn,
        }
        md.append(
            f"| {sig}{' (primary)' if sig == primary else ''} | {len(us)} | {a:.3f} [{a_lo:.3f}, {a_hi:.3f}] "
            f"| {rm.mean():+.4f} | {rn.mean():+.4f} | {(rm - rn).mean():+.4f} [{e_lo:+.4f}, {e_hi:+.4f}] | {v} |"
        )
        out[f"signal/{sig}/auroc"] = a
        out[f"signal/{sig}/auroc_ci"] = [a_lo, a_hi]
        out[f"signal/{sig}/effect"] = float((rm - rn).mean())
        out[f"signal/{sig}/effect_ci"] = [e_lo, e_hi]
        out[f"signal/{sig}/reading"] = v
        out[f"signal/{sig}/n"] = len(us)

    p = per.get(primary)
    if p is None or p["n"] < int(g["min_units"]):
        out.update({"gate/verdict": "incomplete", "gate/pass": False})
        md += [
            "",
            (
                f"**Verdict: incomplete** ({primary}: {p['n'] if p else 0} usable units; at least {g['min_units']} "
                "are needed)."
            ),
        ]
        return "\n".join(md), out
    verdict = p["reading"]
    out.update(
        {
            "gate/primary": primary,
            "gate/primary_auroc": p["auroc"],
            "gate/primary_auroc_ci": p["auroc_ci"],
            "gate/primary_effect": p["effect"],
            "gate/primary_effect_ci": p["effect_ci"],
            "gate/verdict": verdict,
            "gate/pass": verdict == "reacts",
            "gate/readings": {s: v["reading"] for s, v in per.items()},
        }
    )
    md += [
        "",
        (
            f"Rule (pre-registered, on {primary}): AUROC ≥ {g['reacts_auroc_min']} and the paired difference's CI "
            f"above 0 → reacts; AUROC ≤ {g['opposite_auroc_max']} and the CI below 0 → reacts_opposite; "
            f"|AUROC − 0.5| < {g['no_reaction_band']} → no_reaction; otherwise weak. **Verdict: {verdict}** "
            f"(AUROC {p['auroc']:.3f}). `gate/pass` = reacts. The other rows are reported, not deciding."
        ),
    ]

    # Secondary (reported): DSTP's simulated trigger in [t, t + W), masked (hit) vs unmasked (false alarm)
    us, cl = p["units"], [u["id"] for u in p["units"]]
    if "trig_after" in us[0]["signals"][primary]["mask"]:
        hit = np.array([float(u["signals"][primary]["mask"]["trig_after"] > 0) for u in us])
        fa = np.array([float(u["signals"][primary]["null"]["trig_after"] > 0) for u in us])
        lo, hi = cluster_bootstrap(cl, lambda ix: float(hit[ix].mean() - fa[ix].mean()), n_boot, seed)
        below = {
            k: np.array(
                [
                    (u["signals"][primary][k]["below_after"] or 0) - (u["signals"][primary][k]["below_before"] or 0)
                    for u in us
                ]
            )
            for k in ("mask", "null")
        }
        out.update(
            {
                "secondary/hit_rate": float(hit.mean()),
                "secondary/false_alarm_rate": float(fa.mean()),
                "secondary/hit_minus_false_alarm": float(hit.mean() - fa.mean()),
                "secondary/hit_minus_false_alarm_ci": [lo, hi],
                "secondary/below_tau_change_masked": float(below["mask"].mean()),
                "secondary/below_tau_change_null": float(below["null"].mean()),
            }
        )
        md += [
            "",
            (
                f"**Secondary (reported):** DSTP's trigger simulated on {primary} (τ {tau}, L {L}) fires in "
                f"[t, t+{w}) in {fmt_pct(hit.mean())} % of masked traces (hits) and {fmt_pct(fa.mean())} % of "
                f"unmasked ones (false alarms): difference {100 * (hit.mean() - fa.mean()):+.1f} points {fmt_ci(lo, hi)}. Share of steps below τ, after − before: masked "
                f"{100 * below['mask'].mean():+.1f} points, unmasked {100 * below['null'].mean():+.1f}."
            ),
        ]

    # By mask fraction, and inside thinking only (reported)
    md += ["", "| subset | n | AUROC (primary) |", "|---|---|---|"]
    for frac in sorted({u["frac"] for u in us}):
        ix = np.array([i for i, u in enumerate(us) if u["frac"] == frac])
        a = auroc(p["rm"][ix], p["rn"][ix])
        out[f"by_frac/{frac:g}/auroc"] = a
        out[f"by_frac/{frac:g}/n"] = len(ix)
        md.append(f"| mask from {frac:g} | {len(ix)} | {_fmt(a)} |")
    if us[0].get("think_close_known"):  # think_end None: no </think> in the trace, so all of it is thinking
        ix = np.array(
            [
                i
                for i, u in enumerate(us)
                if all(e is None or u["t"] + w <= e for e in (u.get("think_end_mask"), u.get("think_end_null")))
            ],
            dtype=int,
        )
        a = auroc(p["rm"][ix], p["rn"][ix]) if len(ix) else float("nan")
        out["thinking_only/auroc"], out["thinking_only/n"] = a, len(ix)
        md.append(f"| both windows inside thinking (before `</think>`) | {len(ix)} | {_fmt(a)} |")
    else:
        md.append("| both windows inside thinking | — | not computed (no tokenizer on the server) |")

    # Profile around t (reported): the primary signal's mean in bins, masked vs unmasked
    prof = [
        (u["signals"][primary]["mask"].get("profile") or [], u["signals"][primary]["null"].get("profile") or [])
        for u in us
    ]
    nb = max((len(a) for a, _ in prof), default=0)
    span, bin_ = st.get("profile_span"), st.get("profile_bin")
    if nb and span and bin_:
        md += [
            "",
            f"Profile of {primary} around t (mean over units; bins of {bin_} steps):",
            "",
            "| steps from t | masked | unmasked | n |",
            "|---|---|---|---|",
        ]
        for k in range(nb):
            mv = [a[k] for a, _ in prof if k < len(a) and a[k] is not None]
            nv = [b[k] for _, b in prof if k < len(b) and b[k] is not None]
            lo_ = -span + k * bin_
            md.append(
                f"| [{lo_:+d}, {lo_ + bin_:+d}) | {_fmt(float(np.mean(mv)) if mv else None, 4)} "
                f"| {_fmt(float(np.mean(nv)) if nv else None, 4)} | {min(len(mv), len(nv))} |"
            )

    # Selectivity (reported): DSTP's simulated trigger rate per trace, by condition (traces.jsonl)
    tr_file = Path(dirs[name]) / "traces.jsonl" if dirs and name in dirs else None
    if tr_file is not None and tr_file.exists():
        traces = [json.loads(line) for line in tr_file.read_text().splitlines() if line.strip()]
        md += [
            "",
            (
                f"**Selectivity (reported):** DSTP's trigger simulated on {primary} over whole traces. G11's DSTP "
                "(score over FastV's retained tokens) fired 15 times per 1,000 tokens on Vision Dominant (median)."
            ),
            "",
            (
                "| condition | traces | triggers per 1,000 steps, median | steps below τ, median % "
                "| traces with a trigger % |"
            ),
            "|---|---|---|---|---|",
        ]
        for c in dict.fromkeys(t["condition"] for t in traces):
            ds = [t["dstp"][primary] for t in traces if t["condition"] == c and primary in (t.get("dstp") or {})]
            if not ds:
                continue
            rate = median(d["per_1000"] for d in ds)
            bel = median(d["below_tau_share"] for d in ds if d["below_tau_share"] is not None)
            anyt = sum(d["triggers"] > 0 for d in ds) / len(ds)
            out[f"selectivity/{c}/per_1000_median"] = rate
            out[f"selectivity/{c}/below_tau_median"] = bel
            out[f"selectivity/{c}/any_trigger_rate"] = anyt
            md.append(f"| {c} | {len(ds)} | {rate:.1f} | {fmt_pct(bel)} | {fmt_pct(anyt)} |")
        f0 = {t["id"]: t["changed"] for t in traces if t["condition"] == g.get("f0", "img-f0")}
        full = {
            t["id"]: t["dstp"][primary]["per_1000"]
            for t in traces
            if t["condition"] == st.get("null_condition", "full") and primary in (t.get("dstp") or {})
        }
        pos = [full[i] for i in full if f0.get(i) is True]
        neg = [full[i] for i in full if f0.get(i) is False]
        if pos and neg:
            a = auroc(pos, neg)
            out["selectivity/item_auroc_f0_changed"] = a
            md += [
                "",
                (
                    f"Per problem: the unmasked trace's trigger rate separates the problems whose answer the image "
                    f"cut from 0 changes ({len(pos)}) from the rest ({len(neg)}) with AUROC {a:.3f} (0.5 = chance)."
                ),
            ]
        lens = [t for t in traces if t.get("steps_len") is not None and t["steps_len"] != t["T"]]
        out["gate/flag_steps_length_mismatch"] = len(lens)
        if lens:
            md += [
                "",
                (
                    f"**Flag:** {len(lens)} traces have a step log whose length differs from the trace length "
                    "(windows use the shorter)."
                ),
            ]
    return "\n".join(md), out


def _passes_by_problem(rows: Rows) -> dict[str, dict[str, dict[str, Any]]]:
    """{problem id: {pass name: pass summary, plus '_row': the problem row}} over eligible rows (last row per id)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r.get("eligible"):
            d = {p["pass"]: p for p in r.get("passes", [])}
            d["_row"] = r
            out[r["id"]] = d
    return out


def analyze_g16(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G16 (E015): teacher-forced passes over E013's unmasked traces. A: when (decode step) and where (layers) hiding
    the image still moves the reasoning's next-token predictions, against never having it. B: where DSTP's repair of
    FastV comes from."""
    import numpy as np

    from .step_signals import cluster_bootstrap
    from .tf_measures import band_verdict, ratio_of_sums, repair, time_verdict

    n_boot, seed = int(g.get("n_boot", 2000)), int(g.get("seed", 0))
    neg, margin = float(g["negligible_ratio"]), float(g["margin"])
    mp = _passes_by_problem(runs.get(g.get("map", "map"), []))
    dp = _passes_by_problem(runs.get(g.get("dstp", "dstp"), []))
    out: dict[str, Any] = {}
    md = [
        "## G16: when and where the thinking model needs the image; where DSTP's repair comes from (E015)",
        "",
        (
            "Teacher-forced passes over E013's unmasked traces: every pass reads the same text, so a masked pass differs "
            "from the unmasked one only by its mask. Per decode step, KL(unmasked ‖ masked) of the next-token "
            f"distribution. Ratios are Σ over problems; CIs resample problems ({n_boot:,} times)."
        ),
        "",
    ]

    def boot(ids: list[str], stat) -> tuple[float, float]:
        return cluster_bootstrap(ids, lambda ix: stat(np.asarray(ix)), n_boot=n_boot, seed=seed)

    # ---------------- A: the map
    # The main readout (revised 2026-12-17, before any run) is the reasoning steps themselves. For a step t and a
    # set of layers: the mean KL over the thinking steps after t with the image hidden from t in those layers,
    # divided by the same steps' mean KL with the image hidden from step 0 in all layers. 0 means the text written
    # before t already carries what the image gave these steps. 1 means they lose as much as if there had never
    # been an image. The answer readout is secondary: under teacher forcing the answer mostly repeats the
    # reasoning's conclusion, so it barely moves whatever is hidden.
    ref = "img@0/all"
    rows_m = [d["_row"] for d in mp.values()]
    out["gate/n_map"] = len(mp)
    out["gate/argmax_agreement_mean"] = (
        round(float(np.mean([r["argmax_agreement"] for r in rows_m])), 4) if rows_m else None
    )
    again = [d["unmasked-again"]["kl_all"] for d in mp.values() if "unmasked-again" in d]
    out["gate/flag_nondeterministic"] = bool(again and max(again) > 0)
    st_m = next((d["_row"].get("settings") for d in mp.values() if d["_row"].get("settings")), None) or g
    st_d = next((d["_row"].get("settings") for d in dp.values() if d["_row"].get("settings")), None) or g
    times = [str(t) for t in st_m.get("times", [])]
    sets = list(st_m.get("layer_sets", []))

    def cell(t: str, ls: str) -> str:
        return f"img@{t}/{ls}"

    def den_at(i: str, t: str) -> float | None:
        return ((mp[i].get(ref) or {}).get("kl_from") or {}).get(t)

    def ratio(pairs: list[tuple[str, float, float]]) -> tuple[float, tuple[float, float], int]:
        if not pairs:
            return float("nan"), (float("nan"), float("nan")), 0
        ids = [x[0] for x in pairs]
        num, den = np.array([x[1] for x in pairs]), np.array([x[2] for x in pairs])
        return ratio_of_sums(num, den), boot(ids, lambda ix: ratio_of_sums(num, den, ix)), len(pairs)

    def think_ratio(t: str, ls: str):
        name = cell(t, ls)
        return ratio(
            [
                (i, mp[i][name]["kl_think_after"], den_at(i, t))
                for i in mp
                if name in mp[i] and mp[i][name].get("kl_think_after") is not None and den_at(i, t) is not None
            ]
        )

    def floor_at(t: str) -> float:
        pairs = [(i, ((mp[i].get("null") or {}).get("kl_from") or {}).get(t), den_at(i, t)) for i in mp]
        pairs = [x for x in pairs if x[1] is not None and x[2] is not None]
        return (
            ratio_of_sums(np.array([x[1] for x in pairs]), np.array([x[2] for x in pairs])) if pairs else float("nan")
        )

    floors = {t: floor_at(t) for t in times}
    used_floor = [v for t, v in floors.items() if int(t) <= int(g["gradual_by"])]
    out["gate/floor_ratio"] = {t: (round(v, 5) if v == v else None) for t, v in floors.items()}
    out["gate/flag_floor"] = bool(not used_floor or any(v != v or v > float(g["floor_max"]) for v in used_floor))
    md += [
        f"### A. The map ({len(mp)} traces)",
        "",
        (
            "Cell (t, layers): the image hidden from decode step t on, in those layers only (the prompt still reads it). "
            "**Ratio** = Σ over problems of the mean KL over thinking steps [t, end) in that cell ÷ Σ of the same steps' mean "
            "KL with the image hidden from step 0 in every layer. 0: what the image gave those steps is already in the text "
            "written before t; 1: they lose as much as if the image had never been there."
        ),
        "",
        (
            f"Round-off floor: the null pass (nothing hidden, the masked kernel path) on the same steps, as a ratio; flag "
            f"above {g['floor_max']} for t ≤ {g['gradual_by']}: {'**raised**' if out['gate/flag_floor'] else 'not raised'}. "
            "A floor can only raise ratios (make the image look more needed), so it is reported, not blocking. "
            f"Second unmasked pass: {'**differs**' if out['gate/flag_nondeterministic'] else 'identical'}. "
            f"Argmax of the unmasked pass = the trace's token on {_fmt(out['gate/argmax_agreement_mean'])} of steps."
        ),
        "",
        "| t \\ layers | " + " | ".join(sets) + " | floor | n |",
        "|---|" + "---|" * (len(sets) + 2),
    ]
    grid: dict[str, dict[str, Any]] = {}
    for t in times:
        cells, n_t = [], 0
        for ls in sets:
            r, ci, n = think_ratio(t, ls)
            grid.setdefault(t, {})[ls] = {
                "ratio": None if r != r else round(r, 4),
                "ci": [round(c, 4) for c in ci] if ci[0] == ci[0] else None,
                "n": n,
            }
            cells.append(f"{_fmt(r)} [{_fmt(ci[0], 2)}, {_fmt(ci[1], 2)}]" if r == r else "—")
            n_t = max(n_t, n)
        md.append(f"| {t} | " + " | ".join(cells) + f" | {_fmt(floors[t], 4)} | {n_t} |")
    out["gate/think_ratio"] = grid
    tr = {int(t): grid[t]["all"]["ratio"] for t in times if grid.get(t, {}).get("all", {}).get("ratio") is not None}
    enough = len(mp) >= int(g["min_problems"])
    out["gate/time_verdict"] = (
        time_verdict(tr, int(g["early_by"]), int(g["gradual_by"]), neg) if enough else "incomplete"
    )
    loose = float(g.get("loose_ratio", 0.25))
    out["gate/first_t_at_loose_ratio"] = next((t for t in sorted(tr) if tr[t] <= loose), None)
    top_order = [s for s in g.get("top_sets", []) if s in sets]  # most layers first

    def at0(s: str) -> float | None:
        return grid.get("0", {}).get(s, {}).get("ratio")

    out["gate/layers_givable_from_0"] = (
        next((s for s in top_order if at0(s) is not None and at0(s) <= neg), None) if enough else None
    )
    bands = [s for s in g.get("bands", []) if s in sets]
    band_r = {s: at0(s) for s in bands}
    out["gate/reading_band"] = max((s for s in bands if band_r[s] is not None), key=lambda s: band_r[s], default=None)
    md += [
        "",
        (
            f"- **A1, time:** `{out['gate/time_verdict']}`: the first t whose all-layer ratio is ≤ {neg} "
            f"(early: by step {g['early_by']}; gradual: by {g['gradual_by']}; late: not by then). The first t at ≤ "
            f"{loose}: {out['gate/first_t_at_loose_ratio']}."
        ),
        (
            f"- **A2, layers:** from step 0, the largest top set the image can be hidden from at ≤ {neg}: "
            f"`{out['gate/layers_givable_from_0']}` (checked in order {', '.join(top_order)})."
        ),
        "- **A3, depth bands** (from step 0): "
        + ", ".join(f"{s} {_fmt(band_r[s])}" for s in bands)
        + f"; the band whose loss costs most: `{out['gate/reading_band']}`. Band effects need not add up.",
    ]

    # secondary: the answer (finished traces with a closed </think>)
    ans_ids = [i for i, d in mp.items() if d["_row"].get("finished") and (d.get(ref) or {}).get("kl_ans") is not None]
    out["gate/n_map_answer"] = len(ans_ids)

    def ans_ratio(name: str):
        return ratio(
            [
                (i, mp[i][name]["kl_ans"], mp[i][ref]["kl_ans"])
                for i in ans_ids
                if name in mp[i]
                and mp[i][name].get("kl_ans") is not None
                and mp[i][name]["t"] <= (mp[i]["_row"]["think_end"] or 0) + 1
            ]
        )

    md += [
        "",
        f"Secondary, the answer ({len(ans_ids)} finished traces): Σ answer KL of the cell ÷ Σ answer KL hiding from "
        "step 0 in every layer. Mean answer KL hiding from step 0: "
        + _fmt(float(np.mean([mp[i][ref]["kl_ans"] for i in ans_ids])) if ans_ids else float("nan"), 4)
        + " nats per answer token.",
        "",
        "| t | " + " | ".join(sets) + " | n |",
        "|---|" + "---|" * (len(sets) + 1),
    ]
    agrid: dict[str, dict[str, Any]] = {}
    for t in times + ["answer"]:
        cells, n_t = [], 0
        for ls in sets:
            r, ci, n = ans_ratio(cell(t, ls))
            agrid.setdefault(t, {})[ls] = {"ratio": None if r != r else round(r, 4), "n": n}
            cells.append(_fmt(r) if r == r else "—")
            n_t = max(n_t, n)
        md.append(f"| {t} | " + " | ".join(cells) + f" | {n_t} |")
    out["gate/answer_ratio"] = agrid

    # ---------------- B: DSTP's repair of FastV
    md += [
        "",
        f"### B. Where DSTP's repair comes from ({len(dp)} traces)",
        "",
        (
            "Repair = 1 − Σ KL(condition) / Σ KL(FastV 33 %), over every decode step (1: back to the full model; 0: no "
            "better than FastV). dstp-random: DSTP's window count at random steps, averaged over seeds per problem. "
            "fastv-matched: FastV at DSTP's own budget on each problem."
        ),
        "",
        (
            "| condition | repair, all steps [95% CI] | repair, answer | visible image share | KL by thinking segment: "
            "0-64 / 64-256 / 256-1024 / 1024-end |"
        ),
        "|---|---|---|---|---|",
    ]
    ids_b = sorted(dp)
    names = ["fastv33", "dstp", "dstp-early", "dstp-late", "dstp-random", "fastv-matched"] + [
        f"sched{n}" for n in st_d.get("schedule", [])
    ]

    def val(i: str, name: str, key: str) -> float | None:
        if name == "dstp-random":
            xs = [p.get(key) for k, p in dp[i].items() if k.startswith("dstp-random") and isinstance(p, dict)]
            xs = [x for x in xs if x is not None]
            return float(np.mean(xs)) if xs else None
        p = dp[i].get(name)
        return None if p is None else p.get(key)

    def arr(name: str, key: str, ids: list[str]) -> np.ndarray:
        return np.array([val(i, name, key) for i in ids], dtype=float)

    rep: dict[str, Any] = {}
    base_all = arr("fastv33", "kl_all", ids_b) if ids_b else np.array([])
    ans_b = [i for i in ids_b if val(i, "fastv33", "kl_ans") is not None]
    base_ans = arr("fastv33", "kl_ans", ans_b) if ans_b else np.array([])
    for name in names:
        have = [i for i in ids_b if val(i, name, "kl_all") is not None]
        if not have or len(have) != len(ids_b):
            continue
        c = arr(name, "kl_all", ids_b)
        r = repair(c, base_all)
        ci = boot(ids_b, lambda ix, c=c: repair(c, base_all, ix))
        ra = repair(arr(name, "kl_ans", ans_b), base_ans) if ans_b else float("nan")
        vis = (
            float(np.mean([val(i, name, "vis") for i in ids_b]))
            if name != "dstp-random"
            else float(np.mean([val(i, "dstp-random", "vis") for i in ids_b]))
        )
        segs = []
        for sk in ("0-64", "64-256", "256-1024", "1024-end"):
            xs = []
            for i in ids_b:
                ps = (
                    [p for k, p in dp[i].items() if isinstance(p, dict) and k.startswith("dstp-random")]
                    if name == "dstp-random"
                    else [dp[i].get(name) or {}]
                )
                v = [(p.get("kl_seg") or {}).get(sk) for p in ps]
                v = [x for x in v if x is not None]
                if v:
                    xs.append(float(np.mean(v)))
            segs.append(_fmt(float(np.mean(xs)), 4) if xs else "—")
        rep[name] = {
            "repair": round(r, 4),
            "ci": [round(ci[0], 4), round(ci[1], 4)],
            "repair_answer": None if ra != ra else round(ra, 4),
            "visible": round(vis, 4),
        }
        md.append(
            f"| {name} | {_fmt(r)} [{_fmt(ci[0], 2)}, {_fmt(ci[1], 2)}] | {_fmt(ra)} | {_fmt(vis)} | {' / '.join(segs)} |"
        )
    out["gate/repair"] = rep

    def delta(a: str, b: str) -> tuple[float, tuple[float, float]]:
        if a not in rep or b not in rep:
            return float("nan"), (float("nan"), float("nan"))
        ca, cb = arr(a, "kl_all", ids_b), arr(b, "kl_all", ids_b)
        d = repair(ca, base_all) - repair(cb, base_all)
        return d, boot(ids_b, lambda ix: repair(ca, base_all, ix) - repair(cb, base_all, ix))

    r_dstp = rep.get("dstp", {}).get("repair", float("nan"))
    enough_b = len(ids_b) >= int(g["min_problems"])
    readable = enough_b and r_dstp == r_dstp and r_dstp >= float(g["min_repair"])
    d_t, ci_t = delta("dstp", "dstp-random")
    d_b, ci_b = delta("dstp", "fastv-matched")
    timing = {"above": "informative", "same": "no_better_than_random", "below": "worse_than_random"}
    budget = {"above": "beats_budget", "same": "budget", "below": "below_budget"}
    out["gate/timing_verdict"] = (
        timing.get(band_verdict(d_t, ci_t, margin), "unclear")
        if readable
        else ("incomplete" if not enough_b else "no_repair")
    )
    out["gate/budget_verdict"] = (
        budget.get(band_verdict(d_b, ci_b, margin), "unclear")
        if readable
        else ("incomplete" if not enough_b else "no_repair")
    )
    out["gate/timing_delta"], out["gate/timing_delta_ci"] = round(d_t, 4) if d_t == d_t else None, list(ci_t)
    out["gate/budget_delta"], out["gate/budget_delta_ci"] = round(d_b, 4) if d_b == d_b else None, list(ci_b)
    share_e = rep.get("dstp-early", {}).get("repair", float("nan")) / r_dstp if readable else float("nan")
    share_l = rep.get("dstp-late", {}).get("repair", float("nan")) / r_dstp if readable else float("nan")
    es = float(g["early_share"])
    out["gate/early_share"] = None if share_e != share_e else round(share_e, 4)
    out["gate/late_share"] = None if share_l != share_l else round(share_l, 4)
    out["gate/early_late_verdict"] = (
        ("incomplete" if not enough_b else "no_repair")
        if not readable
        else ("early" if share_e >= es else "late" if share_l >= es else "both")
    )
    sname = f"sched{g['schedule_for_pass']}"
    d_s, ci_s = delta(sname, "dstp")
    out["gate/schedule_delta"], out["gate/schedule_delta_ci"] = (round(d_s, 4) if d_s == d_s else None), list(ci_s)
    out["gate/schedule_matches"] = bool(d_s == d_s and d_s > -margin) if enough_b else None
    md += [
        "",
        (
            f"- **B1, trigger timing:** DSTP − random timing = {_fmt(d_t)} [{_fmt(ci_t[0])}, {_fmt(ci_t[1])}] → "
            f"`{out['gate/timing_verdict']}` (margin {margin})."
        ),
        (
            f"- **B2, budget:** DSTP − FastV at DSTP's budget = {_fmt(d_b)} [{_fmt(ci_b[0])}, {_fmt(ci_b[1])}] → "
            f"`{out['gate/budget_verdict']}`."
        ),
        (
            f"- **B3, early vs late:** DSTP's windows before step {st_d.get('split', '?')} keep {_fmt(share_e)} of its repair, "
            f"those after {_fmt(share_l)} → `{out['gate/early_late_verdict']}` (at ≥ {es})."
        ),
        (
            f"- **B4, schedule:** {sname} − DSTP = {_fmt(d_s)} [{_fmt(ci_s[0])}, {_fmt(ci_s[1])}]; matches DSTP (above "
            f"−{margin}): {out['gate/schedule_matches']}. Compare the visible image shares: the schedule's budget is "
            "not DSTP's."
        ),
    ]

    ok = enough and out["gate/time_verdict"] in ("early", "gradual") and bool(out["gate/schedule_matches"])
    out["gate/pass"] = bool(ok)
    md += [
        "",
        (
            f"**gate/pass: {out['gate/pass']}** (needs: ≥ {g['min_problems']} traces, A1 early or gradual, and B4 "
            "schedule matching DSTP). Pass unlocks the free-generation test "
            "of the schedule against DSTP and FastV (main tier); otherwise the human decides."
        ),
    ]
    return "\n".join(md), out


ANALYZERS = {
    "G11": analyze_g11,
    "G12": analyze_g12,
    "G13": analyze_g13,
    "G14": analyze_g14,
    "G15": analyze_g15,
    "G16": analyze_g16,
}

from .wherewhat_analysis import ANALYZERS as _WHERE_WHAT

ANALYZERS.update(_WHERE_WHAT)

from .followup_analysis import ANALYZERS as _FOLLOWUP

ANALYZERS.update(_FOLLOWUP)

from .schedule_analysis import ANALYZERS as _SCHEDULE

ANALYZERS.update(_SCHEDULE)

from .positions_analysis import ANALYZERS as _POSITIONS

ANALYZERS.update(_POSITIONS)

from .frozen_analysis import ANALYZERS as _FROZEN

ANALYZERS.update(_FROZEN)

from .visionpulse_analysis import ANALYZERS as _VISIONPULSE

ANALYZERS.update(_VISIONPULSE)

from .schedule_design_analysis import ANALYZERS as _SCHEDULE_DESIGN

ANALYZERS.update(_SCHEDULE_DESIGN)

from .lookup_analysis import ANALYZERS as _LOOKUPS

ANALYZERS.update(_LOOKUPS)
