"""G25-G27 (E024-E026): does showing the whole image for the opening of the trace, and pruning after it, beat
pruning evenly at the same visible budget in free generation?

Every comparison is paired by problem: accuracy difference with a percentile-bootstrap 95 % CI, and an exact McNemar
test. Accuracy "at cap c" counts a trace as right only if it is right and at most c tokens long. Decoding is greedy,
so this equals running the same trace with a cap of c, and one run gives the accuracy at every cap up to its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .gate_stats import TOKEN_CAPS, discordant, fmt_ci, fmt_pct, paired_diff

Rows = list[dict[str, Any]]  # gate_analysis imports this module, so its helpers are imported inside the functions


def right_at(row: dict[str, Any], cap: int) -> bool:
    return bool(row["correct"]) and row["output_tokens"] <= cap


def finished_at(row: dict[str, Any], cap: int) -> bool:
    return not row["hit_cap"] and row["output_tokens"] <= cap


def share_at(rows: Rows, cap: int) -> float:
    """Mean visible image share over the first `cap` decode steps of each trace."""
    return sum((r.get("visible_by_cap") or {}).get(str(cap), r["visible_visual_frac"]) for r in rows) / len(rows)


def compare(a: Rows, b: Rows, cap: int, measure=right_at) -> dict[str, Any]:
    """a minus b in points over the problems both have, counting only traces that fit within `cap` tokens."""
    from .gate_analysis import _paired

    x, y, unpaired = _paired(a, b)
    xa, ya = [measure(r, cap) for r in x], [measure(r, cap) for r in y]
    d, dc = paired_diff(xa, ya), discordant(xa, ya)
    return {
        "n": d["n"],
        "diff": round(100 * d["diff"], 6),
        "lo": 100 * d["lo"],
        "hi": 100 * d["hi"],
        "only_a": dc["only_a"],
        "only_b": dc["only_b"],
        "p": dc["mcnemar_p"],
        "unpaired": unpaired,
    }


def lost_unfinished(full: Rows, other: Rows, cap: int) -> tuple[int, int]:
    """(problems `full` solves and `other` does not, how many of those `other` left unfinished at the cap)."""
    from .gate_analysis import _paired

    x, y, _ = _paired(full, other)
    lost = [r for f, r in zip(x, y) if right_at(f, cap) and not right_at(r, cap)]
    return len(lost), sum(not finished_at(r, cap) for r in lost)


def _line(name: str, c: dict[str, Any]) -> str:
    return (
        f"| {name} | {c['n']} | {c['diff']:+.1f} {fmt_ci(c['lo'] / 100, c['hi'] / 100)} "
        f"| {c['only_a']} / {c['only_b']} | {c['p']:.3g} |"
    )


def _put(out: dict[str, Any], key: str, c: dict[str, Any]) -> None:
    out.update(
        {
            f"{key}/points": c["diff"],
            f"{key}/ci": [c["lo"], c["hi"]],
            f"{key}/p": c["p"],
            f"{key}/gained_lost": [c["only_a"], c["only_b"]],
        }
    )


def _by_role(runs: dict[str, Rows], g: dict[str, Any]) -> dict[str, Rows]:
    """The rows of the gate's conditions, keyed by role. MathVerse runs arrive as "vd/<condition>"."""
    runs = {k.split("/", 1)[-1]: v for k, v in runs.items()}
    return {r: runs[c] for r, c in g["conditions"].items() if c in runs}


def _report(
    runs: dict[str, Rows], g: dict[str, Any], title: str, pairs: Sequence[tuple[str, str]]
) -> tuple[list[str], dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    """The tables every gate here shares. `pairs` are (role, role) comparisons, in points, at the deciding cap."""
    from .gate_analysis import _cond_table

    runs = {k.split("/", 1)[-1]: v for k, v in runs.items()}  # MathVerse runs arrive as "vd/<condition>"
    conds, cap = g["conditions"], int(g["cap"])
    have = {r: runs[c] for r, c in conds.items() if c in runs}
    n_want = int(g["n_problems"])
    bad = [f"{conds[r]} (missing)" for r in conds if r not in have] + [
        f"{conds[r]} ({len(v)}/{n_want})" for r, v in have.items() if len(v) != n_want
    ]
    sets = {frozenset(r["id"] for r in v) for v in have.values()}
    if len(sets) > 1:
        bad.append("the conditions cover different problems")
    out: dict[str, Any] = {"gate/complete": not bad}
    ref = conds.get("full", next(iter(conds.values())))
    tab, stats = _cond_table("Each condition at its own cap", runs, list(conds.values()), ref)
    md = [f"## {title}", "", tab]
    for c, s in stats.items():
        out.update({f"{c}/accuracy": s["acc"], f"{c}/visible": s["visible"], f"{c}/hit_cap_rate": s["hit_cap"]})
    longest = max((r["output_tokens"] for v in have.values() for r in v), default=0)
    caps = [c for c in TOKEN_CAPS if c <= max(cap, longest)]
    md += [
        "### Accuracy / finished traces (%) by token cap",
        "",
        "| condition | " + " | ".join(str(c) for c in caps) + " |",
        "|---|" + "---|" * len(caps),
    ]
    for r, v in have.items():
        cells = []
        for c in caps:
            acc, fin = (sum(f(x, c) for x in v) / len(v) for f in (right_at, finished_at))
            out[f"{conds[r]}/accuracy_at_{c}"], out[f"{conds[r]}/finished_at_{c}"] = acc, fin
            cells.append(f"{fmt_pct(acc)} / {fmt_pct(fin)}")
        md.append(f"| {conds[r]} | " + " | ".join(cells) + " |")
    md += [
        "",
        f"### Paired differences at {cap} tokens (points)",
        "",
        "| comparison | n | difference [95 % CI] | gained / lost | McNemar p |",
        "|---|---|---|---|---|",
    ]
    done: dict[tuple[str, str], dict[str, Any]] = {}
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
                md.append(
                    f"- {conds[r]}: of the {k} problems full solves and it does not, {u} are unfinished at {cap}."
                )
    if "sched" in have and "matched" in have:
        gap = share_at(have["sched"], cap) - share_at(have["matched"], cap)
        out["gate/budget_gap"] = gap
        out["gate/flag_budget"] = abs(gap) > float(g["max_budget_gap"])
        md.append(
            f"\nVisible budget over the first {cap} steps, schedule − matched: {gap:+.4f}"
            + (" (**flag**: above the limit, the budgets are not matched)" if out["gate/flag_budget"] else ".")
        )
    if bad:
        md.append("\nIncomplete: " + "; ".join(bad) + ".")
    return md, out, done


def _close(md: list[str], out: dict[str, Any], verdict: str, passed: bool, rule: str) -> tuple[str, dict[str, Any]]:
    out["gate/verdict"], out["gate/pass"] = verdict, bool(passed)
    return "\n".join(
        md + ["", f"Rule (pre-registered): {rule}", f"**Verdict: {verdict}** (gate/pass: {bool(passed)})"]
    ), out


def analyze_g25(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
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


def _sign(c: dict[str, Any], alpha: float = 0.05) -> str:
    """ "win" or "loss" when the confidence interval excludes 0 and McNemar's test agrees, else "unresolved"."""
    if c["lo"] > 0 and c["p"] < alpha:
        return "win"
    if c["hi"] < 0 and c["p"] < alpha:
        return "loss"
    return "unresolved"


# ----------------------------------------------------------------------------- D1 (E025 amendment 3)
# Reported beside G26 and used by G31 (E031). Nothing here changes G26's pass rule or verdict.

D1_CONTRASTS = {"A": ("sched", "matched"), "B": ("sched", "prompt"), "C": ("prompt", "matched")}


def shown(c: dict[str, Any]) -> bool:
    """ "a minus b" is shown when its 95 % CI is above 0 and McNemar p < 0.05. Anything else is not shown."""
    return _sign(c) == "win"


def d1_label(a: bool, b: bool, c: bool) -> str:
    """D1 from whether A (sched minus matched), B (sched minus prompt) and C (prompt minus matched) are shown. The
    first line that applies decides."""
    if a and b:
        return "opening"
    if c:
        return "prompt"
    if a:
        return "not_separated"
    return "no_effect_shown"


def read_d1(
    sched: Rows | None,
    matched: Rows | None,
    prompt: Rows | None,
    cap: int,
    max_budget_gap: float,
    complete: bool = True,
) -> dict[str, Any]:
    """D1 from the rows of sched256, fastv-matched and prompt-matched. G26 calls it with its own conditions and G31
    with E025's finished runs, so both read the same thing.

    `complete` says whether the analysis that supplies the rows is complete. If it is not, or the visible budget of
    fastv-matched or of prompt-matched differs from sched256's by more than `max_budget_gap`, D1 is "not_read" and
    `why` says which. The rows are not touched when `complete` is False, so they may be missing then."""
    if not complete:
        return {"label": "not_read", "why": "the analysis is incomplete"}
    rows = {"sched": sched, "matched": matched, "prompt": prompt}
    for role, name in (("matched", "matched FastV"), ("prompt", "matched FastV with an unpruned prompt")):
        if abs(share_at(sched, cap) - share_at(rows[role], cap)) > max_budget_gap:
            return {"label": "not_read", "why": f"the visible budgets of the schedule and {name} are not matched"}
    contrasts = {k: compare(rows[a], rows[b], cap) for k, (a, b) in D1_CONTRASTS.items()}
    seen = {k: shown(c) for k, c in contrasts.items()}
    return {"label": d1_label(seen["A"], seen["B"], seen["C"]), "contrasts": contrasts, "shown": seen}


def d1_lines(d1: dict[str, Any], names: dict[str, str], cap: int) -> list[str]:
    """The D1 section of an analysis. `names` maps the roles sched, matched and prompt to condition names."""
    md = [f"### D1 (E025 amendment 3): {d1['label']}", ""]
    if "contrasts" not in d1:
        return md + [f"D1 is not read because {d1['why']}."]
    md += [f"| | comparison at {cap} tokens | difference in points [95 % CI] | McNemar p | |", "|---|---|---|---|---|"]
    for key, (a, b) in D1_CONTRASTS.items():
        c = d1["contrasts"][key]
        md.append(
            f"| {key} | {names[a]} minus {names[b]} | {c['diff']:+.1f} {fmt_ci(c['lo'] / 100, c['hi'] / 100)} "
            f"| {c['p']:.3g} | {'shown' if d1['shown'][key] else 'not shown'} |"
        )
    return (
        md
        + [
            "",
            (
                "Shown means that the 95 % CI is above 0 and McNemar p < 0.05. The first line that applies "
                "decides: A and B shown is `opening`, else C shown is `prompt`, else A shown is `not_separated`, else "
                "`no_effect_shown`. C is not corrected for multiple comparisons."
            ),
        ]
        + (
            ["", "A is a loss here: the schedule does worse than matched FastV."]
            if _sign(d1["contrasts"]["A"]) == "loss"
            else []
        )
    )


def by_thirds(full: Rows, sched: Rows, matched: Rows, cap: int) -> list[dict[str, Any]]:
    """A (sched minus matched) in each third of the problems, from the shortest traces of the full model to the
    longest, ties broken by id. Descriptive only: it decides nothing."""
    from .gate_analysis import _by_id

    f, s, m = _by_id(full), _by_id(sched), _by_id(matched)
    ids = sorted((i for i in f if i in s and i in m), key=lambda i: (f[i]["output_tokens"], i))
    out = []
    for k in range(3):
        part = ids[k * len(ids) // 3 : (k + 1) * len(ids) // 3]
        if not part:
            continue
        a, b = [s[i] for i in part], [m[i] for i in part]
        c = compare(a, b, cap)
        span = [f[part[0]]["output_tokens"], f[part[-1]]["output_tokens"]]
        out.append(
            {
                "third": k + 1,
                "n": len(part),
                "tokens": span,
                "points": c["diff"],
                "ci": [c["lo"], c["hi"]],
                "share_sched": share_at(a, cap),
                "share_matched": share_at(b, cap),
            }
        )
    return out


def _thirds_lines(have: dict[str, Rows], names: dict[str, str], cap: int, out: dict[str, Any]) -> list[str]:
    md = [
        "### A by thirds of the full run's trace length (descriptive, decides nothing)",
        "",
        (
            f"| third | n | tokens of {names['full']} | {names['sched']} minus {names['matched']}, points [95 % CI] "
            f"| visible share {names['sched']} | visible share {names['matched']} |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for t in by_thirds(have["full"], have["sched"], have["matched"], cap):
        out.update({f"thirds/{t['third']}/{k}": v for k, v in t.items() if k != "third"})
        md.append(
            f"| {t['third']} | {t['n']} | {t['tokens'][0]} to {t['tokens'][1]} "
            f"| {t['points']:+.1f} {fmt_ci(t['ci'][0] / 100, t['ci'][1] / 100)} "
            f"| {t['share_sched']:.3f} | {t['share_matched']:.3f} |"
        )
    return md


def _amendment3(text: str, out: dict[str, Any], runs: dict[str, Rows], g: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Add D1 and the thirds table below G26's verdict, which they do not change."""
    have, names, cap = _by_role(runs, g), g["conditions"], int(g["cap"])
    d1 = read_d1(
        have.get("sched"),
        have.get("matched"),
        have.get("prompt"),
        cap,
        float(g["max_budget_gap"]),
        complete=out["gate/complete"],
    )
    out["gate/d1"] = d1["label"]
    md = [""] + d1_lines(d1, names, cap)
    if out["gate/complete"]:
        md += [""] + _thirds_lines(have, names, cap, out)
    return "\n".join([text] + md + [""]), out  # ends the last table before `./ck analyze` adds its notes


def analyze_g26(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
    """G26 (E025): the main comparison on 300 fresh problems. The schedule must beat FastV at the same budget, with
    its interval above 0 and McNemar p below 0.05."""
    md, out, c = _report(
        runs,
        g,
        "G26: protect the opening, 300 fresh problems (E025)",
        [
            ("sched", "matched"),
            ("sched", "prompt"),
            ("sched", "dstp"),
            ("sched", "fastv"),
            ("full", "sched"),
            ("full", "fastv"),
            ("dstp", "fastv"),
            ("prompt", "matched"),
        ],
    )  # amendment 3's C, reported only
    rule = (
        "primary: schedule − FastV at the schedule's budget has a 95 % CI above 0 and McNemar p < 0.05. "
        "Read next, and only if that wins: schedule − FastV at the same budget with an unpruned prompt."
    )

    def close(verdict: str, passed: bool) -> tuple[str, dict[str, Any]]:
        return _amendment3(*_close(md, out, verdict, passed, rule), runs, g)

    if not out["gate/complete"]:
        return close("incomplete", False)
    if out["gate/flag_budget"]:
        return close("budget_mismatch", False)
    primary = _sign(c[("sched", "matched")])
    out["gate/primary"] = primary
    out["gate/opening_beats_prompt_only"] = _sign(c[("sched", "prompt")]) if primary == "win" else "not_tested"
    verdict = {"win": "schedule_wins", "loss": "schedule_loses"}.get(primary, "unresolved")
    md.append(f"\nSecond test (opening of the trace, not only the prompt): {out['gate/opening_beats_prompt_only']}.")
    return close(verdict, primary == "win")


def analyze_g27(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
    """G27 (E026): whether the cost of pruning and the need for the image show again on the 8B model."""
    md, out, c = _report(
        runs,
        g,
        "G27: the main findings on Qwen3-VL-8B-Thinking (E026)",
        [("full", "fastv"), ("full", "hide0"), ("sched", "matched"), ("full", "sched")],
    )
    rule = (
        "replicates if full beats FastV and full beats hiding the image from step 0, each with a 95 % CI above 0 "
        "and McNemar p < 0.05. The schedule's gain is reported with its CI and does not decide."
    )
    if not out["gate/complete"]:
        return _close(md, out, "incomplete", False, rule)
    a, b = _sign(c[("full", "fastv")]), _sign(c[("full", "hide0")])
    out.update(
        {"gate/pruning_cost": a, "gate/image_needed_in_trace": b, "gate/schedule_gain": _sign(c[("sched", "matched")])}
    )
    ok = a == b == "win"
    return _close(md, out, "replicates" if ok else "partly" if "win" in (a, b) else "does_not_replicate", ok, rule)


ANALYZERS = {"G25": analyze_g25, "G26": analyze_g26, "G27": analyze_g27}
