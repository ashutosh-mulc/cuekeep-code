"""G25-G27 (E024-E026): does showing the whole image for the opening of the trace, and pruning after it, beat
pruning evenly at the same visible budget in free generation?

Every comparison is paired by problem: accuracy difference with a percentile-bootstrap 95 % CI, and an exact McNemar
test. Accuracy "at cap c" counts a trace as right only if it is right and at most c tokens long. Decoding is greedy,
so this equals running the same trace with a cap of c, and one run gives the accuracy at every cap up to its own.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from .gate_stats import TOKEN_CAPS, discordant, fmt_ci, fmt_pct, paired_diff

Rows = List[Dict[str, Any]]      # gate_analysis imports this module, so its helpers are imported inside the functions


def right_at(row: Dict[str, Any], cap: int) -> bool:
    return bool(row["correct"]) and row["output_tokens"] <= cap


def finished_at(row: Dict[str, Any], cap: int) -> bool:
    return not row["hit_cap"] and row["output_tokens"] <= cap


def share_at(rows: Rows, cap: int) -> float:
    """Mean visible image share over the first `cap` decode steps of each trace."""
    return sum((r.get("visible_by_cap") or {}).get(str(cap), r["visible_visual_frac"]) for r in rows) / len(rows)


def compare(a: Rows, b: Rows, cap: int, measure=right_at) -> Dict[str, Any]:
    """a minus b in points over the problems both have, counting only traces that fit within `cap` tokens."""
    from .gate_analysis import _paired
    x, y, unpaired = _paired(a, b)
    xa, ya = [measure(r, cap) for r in x], [measure(r, cap) for r in y]
    d, dc = paired_diff(xa, ya), discordant(xa, ya)
    return {"n": d["n"], "diff": round(100 * d["diff"], 6), "lo": 100 * d["lo"], "hi": 100 * d["hi"],
            "only_a": dc["only_a"], "only_b": dc["only_b"], "p": dc["mcnemar_p"], "unpaired": unpaired}


def lost_unfinished(full: Rows, other: Rows, cap: int) -> Tuple[int, int]:
    """(problems `full` solves and `other` does not, how many of those `other` left unfinished at the cap)."""
    from .gate_analysis import _paired
    x, y, _ = _paired(full, other)
    lost = [r for f, r in zip(x, y) if right_at(f, cap) and not right_at(r, cap)]
    return len(lost), sum(not finished_at(r, cap) for r in lost)


def _line(name: str, c: Dict[str, Any]) -> str:
    return (f"| {name} | {c['n']} | {c['diff']:+.1f} {fmt_ci(c['lo'] / 100, c['hi'] / 100)} "
            f"| {c['only_a']} / {c['only_b']} | {c['p']:.3g} |")


def _put(out: Dict[str, Any], key: str, c: Dict[str, Any]) -> None:
    out.update({f"{key}/points": c["diff"], f"{key}/ci": [c["lo"], c["hi"]], f"{key}/p": c["p"],
                f"{key}/gained_lost": [c["only_a"], c["only_b"]]})


def _report(runs: Dict[str, Rows], g: Dict[str, Any], title: str,
            pairs: Sequence[Tuple[str, str]]) -> Tuple[List[str], Dict[str, Any], Dict[Tuple[str, str], Dict[str, Any]]]:
    """The tables every gate here shares. `pairs` are (role, role) comparisons, in points, at the deciding cap."""
    from .gate_analysis import _cond_table
    runs = {k.split("/", 1)[-1]: v for k, v in runs.items()}      # MathVerse runs arrive as "vd/<condition>"
    conds, cap = g["conditions"], int(g["cap"])
    have = {r: runs[c] for r, c in conds.items() if c in runs}
    n_want = int(g["n_problems"])
    bad = [f"{conds[r]} (missing)" for r in conds if r not in have] + \
          [f"{conds[r]} ({len(v)}/{n_want})" for r, v in have.items() if len(v) != n_want]
    sets = {frozenset(r["id"] for r in v) for v in have.values()}
    if len(sets) > 1:
        bad.append("the conditions cover different problems")
    out: Dict[str, Any] = {"gate/complete": not bad}
    ref = conds.get("full", next(iter(conds.values())))
    tab, stats = _cond_table("Each condition at its own cap", runs, list(conds.values()), ref)
    md = [f"## {title}", "", tab]
    for c, s in stats.items():
        out.update({f"{c}/accuracy": s["acc"], f"{c}/visible": s["visible"], f"{c}/hit_cap_rate": s["hit_cap"]})
    longest = max((r["output_tokens"] for v in have.values() for r in v), default=0)
    caps = [c for c in TOKEN_CAPS if c <= max(cap, longest)]
    md += ["### Accuracy / finished traces (%) by token cap", "",
           "| condition | " + " | ".join(str(c) for c in caps) + " |", "|---|" + "---|" * len(caps)]
    for r, v in have.items():
        cells = []
        for c in caps:
            acc, fin = (sum(f(x, c) for x in v) / len(v) for f in (right_at, finished_at))
            out[f"{conds[r]}/accuracy_at_{c}"], out[f"{conds[r]}/finished_at_{c}"] = acc, fin
            cells.append(f"{fmt_pct(acc)} / {fmt_pct(fin)}")
        md.append(f"| {conds[r]} | " + " | ".join(cells) + " |")
    md += ["", f"### Paired differences at {cap} tokens (points)", "",
           "| comparison | n | difference [95 % CI] | gained / lost | McNemar p |", "|---|---|---|---|---|"]
    done: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for a, b in pairs:
        if a in have and b in have:
            c = done[(a, b)] = compare(have[a], have[b], cap)
            _put(out, f"{a}-{b}", c)
            f = compare(have[a], have[b], cap, finished_at)
            _put(out, f"{a}-{b}/finished", f)
            md += [_line(f"{conds[a]} − {conds[b]}", c), _line(f"{conds[a]} − {conds[b]}, finished", f)]
    if "full" in have:
        md.append("")
        for r, v in have.items():
            if r != "full":
                k, u = lost_unfinished(have["full"], v, cap)
                out[f"{conds[r]}/lost"], out[f"{conds[r]}/lost_unfinished"] = k, u
                md.append(f"- {conds[r]}: of the {k} problems full solves and it does not, {u} are unfinished at {cap}.")
    if "sched" in have and "matched" in have:
        gap = share_at(have["sched"], cap) - share_at(have["matched"], cap)
        out["gate/budget_gap"] = gap
        out["gate/flag_budget"] = abs(gap) > float(g["max_budget_gap"])
        md.append(f"\nVisible budget over the first {cap} steps, schedule − matched: {gap:+.4f}"
                  + (" (**flag**: above the limit, the budgets are not matched)" if out["gate/flag_budget"] else "."))
    if bad:
        md.append("\nIncomplete: " + "; ".join(bad) + ".")
    return md, out, done


def _close(md: List[str], out: Dict[str, Any], verdict: str, passed: bool, rule: str) -> Tuple[str, Dict[str, Any]]:
    out["gate/verdict"], out["gate/pass"] = verdict, bool(passed)
    return "\n".join(md + ["", f"Rule (pre-registered): {rule}", f"**Verdict: {verdict}** (gate/pass: {bool(passed)})"]), out


def analyze_g25(runs: Dict[str, Rows], g: Dict[str, Any], **_: Any) -> Tuple[str, Dict[str, Any]]:
    """G25 (E024): go on if the schedule beats FastV at the same budget by the minimum number of points."""
    md, out, c = _report(runs, g, "G25: protect the opening, first check (E024)", [("sched", "matched")])
    need = float(g["min_gain_points"])
    rule = f"pass if schedule − FastV at the schedule's budget is at least {need:g} points, with matched budgets."
    if not out["gate/complete"]:
        return _close(md, out, "incomplete", False, rule)
    ok = c[("sched", "matched")]["diff"] >= need
    if out["gate/flag_budget"]:
        return _close(md, out, "budget_mismatch", False, rule)
    return _close(md, out, "go" if ok else "no_gain", ok, rule)


def _sign(c: Dict[str, Any], alpha: float = 0.05) -> str:
    """"win" or "loss" when the confidence interval excludes 0 and McNemar's test agrees, else "unresolved"."""
    if c["lo"] > 0 and c["p"] < alpha:
        return "win"
    if c["hi"] < 0 and c["p"] < alpha:
        return "loss"
    return "unresolved"


def analyze_g26(runs: Dict[str, Rows], g: Dict[str, Any], **_: Any) -> Tuple[str, Dict[str, Any]]:
    """G26 (E025): the main comparison on 300 fresh problems. The schedule must beat FastV at the same budget, with
    its interval above 0 and McNemar p below 0.05."""
    md, out, c = _report(runs, g, "G26: protect the opening, 300 fresh problems (E025)",
                         [("sched", "matched"), ("sched", "prompt"), ("sched", "dstp"), ("sched", "fastv"),
                          ("full", "sched"), ("full", "fastv"), ("dstp", "fastv")])
    rule = ("primary: schedule − FastV at the schedule's budget has a 95 % CI above 0 and McNemar p < 0.05. "
            "Read next, and only if that wins: schedule − FastV at the same budget with an unpruned prompt.")
    if not out["gate/complete"]:
        return _close(md, out, "incomplete", False, rule)
    if out["gate/flag_budget"]:
        return _close(md, out, "budget_mismatch", False, rule)
    primary = _sign(c[("sched", "matched")])
    out["gate/primary"] = primary
    out["gate/opening_beats_prompt_only"] = _sign(c[("sched", "prompt")]) if primary == "win" else "not_tested"
    verdict = {"win": "schedule_wins", "loss": "schedule_loses"}.get(primary, "unresolved")
    md.append(f"\nSecond test (opening of the trace, not only the prompt): {out['gate/opening_beats_prompt_only']}.")
    return _close(md, out, verdict, primary == "win", rule)


def analyze_g27(runs: Dict[str, Rows], g: Dict[str, Any], **_: Any) -> Tuple[str, Dict[str, Any]]:
    """G27 (E026): whether the cost of pruning and the need for the image show again on the 8B model."""
    md, out, c = _report(runs, g, "G27: the main findings on Qwen3-VL-8B-Thinking (E026)",
                         [("full", "fastv"), ("full", "hide0"), ("sched", "matched"), ("full", "sched")])
    rule = ("replicates if full beats FastV and full beats hiding the image from step 0, each with a 95 % CI above 0 "
            "and McNemar p < 0.05. The schedule's gain is reported with its CI and does not decide.")
    if not out["gate/complete"]:
        return _close(md, out, "incomplete", False, rule)
    a, b = _sign(c[("full", "fastv")]), _sign(c[("full", "hide0")])
    out.update({"gate/pruning_cost": a, "gate/image_needed_in_trace": b, "gate/schedule_gain": _sign(c[("sched", "matched")])})
    ok = a == b == "win"
    return _close(md, out, "replicates" if ok else "partly" if "win" in (a, b) else "does_not_replicate", ok, rule)


ANALYZERS = {"G25": analyze_g25, "G26": analyze_g26, "G27": analyze_g27}
