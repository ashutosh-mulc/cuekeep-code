"""G31 (E031): what does the schedule of E025 need?

E025's schedule, sched256, shows the whole image for the prompt and the first 256 decode steps and then keeps a
third of the image tokens. Two questions remain.

  D2  Is any image needed after the opening? sched256 against q-drop256, which hides the whole image from then on.
  D3  Is a smaller image just as good? The method that D1 picks against q-small, a downsized image with sched256's
      mean visible share.

The rule used everywhere: "a minus b" is shown when the 95 % CI of the paired difference is above 0 and exact McNemar
p < 0.05, counting only traces that fit within the cap. Anything else is not shown.

E025's runs full, sched256, fastv-matched and prompt-matched are the reference runs. They are read from the folders
that the gate block names, are never rerun, and are required: without them the analysis is incomplete. The opening
is what sched256's rows say it was (256 steps in E025), and the other arms must use the same one. gate/pass says
that the deciding arms and the references can be read. D2 and D3 are findings, not pass conditions. The GLM arms are
reported only and never block. An arm that did not do its intervention never counts, so its rows must show what was
done."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .gate_stats import fmt_ci, fmt_pct, wilson
from .schedule_analysis import _put, _sign, compare, d1_lines, finished_at, read_d1, right_at, share_at

Rows = list[dict[str, Any]]  # gate_analysis imports this module, so its helpers are imported inside the functions

OPENING = 256  # E025's opening, assumed only when its sched256 run cannot be read
# the field of the gate block's reference entry, and E025's name for that condition
REFERENCES = {"full": "full", "sched": "sched256", "matched": "fastv-matched", "prompt": "prompt-matched"}
Q_ARMS = ("q-drop256", "q-small")
G_ARMS = ("g-sched256", "g-drop256", "g-small")
METHOD = {"opening": "sched256", "not_separated": "sched256", "prompt": "prompt-matched"}  # D1 picks D3's method


def d2_label(c: dict[str, Any]) -> str:
    """D2 from sched256 minus the arm that keeps no image after the opening."""
    return {"win": "keep_third", "loss": "drop_it"}.get(_sign(c), "neither")


def d3_label(c: dict[str, Any], share_small: float, share_method: float, tolerance: float) -> str:
    """D3 from the method minus the smaller image. The budget guard looks in one direction only, the one in which a
    difference in budget could explain the finding: the method may not win over a smaller image that saw less than it
    did by more than the tolerance, and the smaller image may not win by seeing more."""
    sign, gap = _sign(c), round(share_small - share_method, 9)  # rounded, so an exact boundary is inside
    if sign == "win":
        return "method_over_small" if gap >= -tolerance else "budget_mismatch"
    if sign == "loss":
        return "small_over_method" if gap <= tolerance else "budget_mismatch"
    return "not_shown"


# ----------------------------------------------------------------------------- what counts


def _ids(rows: Rows) -> set[str]:
    return {r["id"] for r in rows}


def _not_applied(rows: Rows, opening: int) -> str | None:
    """Why the mask did not act after the opening, or None. A trace of at most `opening` tokens has no step after it,
    and every longer one has at least one masked attention call per later step."""
    later = [r for r in rows if r["output_tokens"] > opening]
    if not later:
        return f"no trace is longer than {opening} tokens, so nothing was ever hidden"
    if any((r.get("masked_calls") or 0) < r["output_tokens"] - opening for r in later):
        return f"nothing was hidden at some decode steps after step {opening} (masked_calls)"
    return None


def _not_dropped(rows: Rows, opening: int) -> str | None:
    if any(r.get("region") != "image" or r.get("mask_from_step") != opening for r in rows):
        return f"not every row hides the whole image from decode step {opening} (region, mask_from_step)"
    return _not_applied(rows, opening)


def _not_pruned(rows: Rows, opening: int) -> str | None:
    if any(r.get("pruned_from_step") != opening for r in rows):
        return f"not every row prunes from decode step {opening} (pruned_from_step)"
    if any(
        r.get("kept_tokens") is None or not r.get("visual_tokens") or r["kept_tokens"] >= r["visual_tokens"]
        for r in rows
    ):
        return "some rows did not drop any image token (kept_tokens)"
    return _not_applied(rows, opening)


def _schedule_opening(rows: Rows) -> int | None:
    """The decode step from which every row of the schedule prunes, or None if the rows do not agree on one."""
    steps = {r.get("pruned_from_step") for r in rows}
    return None if len(steps) != 1 or None in steps else int(steps.pop())


def _not_smaller(rows: Rows, opening: int) -> str | None:
    if any(not r.get("visual_tokens") or not r.get("full_visual_tokens") for r in rows):
        return "rows have no visual_tokens or full_visual_tokens"
    if any(r["visual_tokens"] >= r["full_visual_tokens"] for r in rows):
        return "some images were not made smaller"
    return None


CHECKS: dict[str, Callable[[Rows, int], str | None]] = {
    "q-drop256": _not_dropped,
    "q-small": _not_smaller,
    "g-sched256": _not_pruned,
    "g-drop256": _not_dropped,
    "g-small": _not_smaller,
}


def _not_whole(rows: Rows, n: int, ids: set[str] | None) -> str | None:
    """Why a run does not hold each of the n problems exactly once, or None."""
    have = _ids(rows)
    if len(rows) != n or len(have) != len(rows):
        return f"{len(have)}/{n} problems, {len(rows)} rows"
    if ids is not None and have != ids:
        return "covers other problems than the runs it is compared with"
    return None


def _reference(folder: str | None) -> tuple[Rows | None, str | None]:
    """(the rows of one of E025's runs, None), or (None, why it cannot be read)."""
    from ..tracking import resolve_path
    from ..tracking.run import read_json
    from .gate_analysis import load_rows

    if not folder:
        return None, "the gate block names no folder"
    d = resolve_path(folder)
    if not (d / "results.jsonl").exists():
        return None, f"no results in {folder}"
    status = (read_json(d / "meta.json") or {}).get("status")
    if status != "ok":
        return None, f"{folder} has not finished, status {status}"
    return load_rows(d), None


def _references(folders: dict[str, str], n: int) -> tuple[dict[str, Rows], int, list[str]]:
    """(the reference runs that can be used, by condition name, the schedule's opening, why the others cannot be
    used). sched256 comes first because it sets the opening and which problems the others must hold."""
    good: dict[str, Rows] = {}
    bad: list[str] = []
    ids: set[str] | None = None
    opening = OPENING
    for role in ("sched", "full", "matched", "prompt"):
        name = REFERENCES[role]
        rows, why = _reference(folders.get(role))
        why = why or _not_whole(rows, n, ids)
        if role == "sched" and not why:
            step = _schedule_opening(rows)
            why = (
                "its rows do not all prune from one decode step (pruned_from_step)"
                if step is None
                else _not_pruned(rows, step)
            )
            opening = opening if why else step
        if why:
            bad.append(f"reference {name} ({why})")
            continue
        good[name] = rows
        ids = _ids(rows) if ids is None else ids
    return good, opening, bad


def _arms(
    names: tuple[str, ...], runs: dict[str, Rows], n: int, opening: int, ids: set[str] | None
) -> tuple[dict[str, Rows], list[str]]:
    """(the arms that can be used, why the others cannot). `ids` are the problems they must hold. If None, the first
    usable arm sets them."""
    good: dict[str, Rows] = {}
    bad: list[str] = []
    for name in names:
        rows = runs.get(name)
        if rows is None:
            bad.append(f"{name} (missing or not finished)")
            continue
        why = _not_whole(rows, n, ids) or CHECKS[name](rows, opening)
        if why:
            bad.append(f"{name} ({why})")
            continue
        good[name] = rows
        ids = _ids(rows) if ids is None else ids
    return good, bad


# ----------------------------------------------------------------------------- tables


def _conditions(entries: list[tuple[str, Rows | None, str]], cap: int, opening: int, out: dict[str, Any]) -> list[str]:
    """One line per condition. `entries` are (name, rows or None, a note for the name)."""
    md = [
        (
            f"| condition | n | accuracy % at {cap} [95 % CI] | finished % at {cap} | mean tokens "
            f"| visible share over the first {cap} steps | traces over {opening} tokens % |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for name, rows, note in entries:
        if not rows:
            md.append(f"| {name}{note} | no rows |" + " |" * 5)
            continue
        n = len(rows)
        k = sum(right_at(r, cap) for r in rows)
        fin = sum(finished_at(r, cap) for r in rows) / n
        tokens = sum(r["output_tokens"] for r in rows) / n
        share = share_at(rows, cap)
        over = sum(r["output_tokens"] > opening for r in rows) / n
        md.append(
            f"| {name}{note} | {n} | {fmt_pct(k / n)} {fmt_ci(*wilson(k, n))} | {fmt_pct(fin)} | {tokens:.0f} "
            f"| {share:.3f} | {fmt_pct(over)} |"
        )
        out.update(
            {
                f"{name}/accuracy": k / n,
                f"{name}/finished": fin,
                f"{name}/mean_output_tokens": tokens,
                f"{name}/share": share,
                f"{name}/over_opening": over,
            }
        )
    return md


def _pairs(
    plan: tuple[tuple[str, str], ...], arms: dict[str, Rows], cap: int, out: dict[str, Any]
) -> tuple[list[str], dict[tuple[str, str], dict[str, Any]]]:
    """The paired differences of the planned pairs whose two sides can be used and hold the same problems."""
    md = [
        f"| comparison at {cap} tokens | n | difference in points [95 % CI] | gained / lost | McNemar p | shown |",
        "|---|---|---|---|---|---|",
    ]
    done: dict[tuple[str, str], dict[str, Any]] = {}
    for a, b in plan:
        if a not in arms or b not in arms or _ids(arms[a]) != _ids(arms[b]):
            continue
        c = done[(a, b)] = compare(arms[a], arms[b], cap)
        _put(out, f"{a}-{b}", c)
        seen = {"win": f"{a} over {b}", "loss": f"{b} over {a}"}.get(_sign(c), "not shown")
        md.append(
            f"| {a} minus {b} | {c['n']} | {c['diff']:+.1f} {fmt_ci(c['lo'] / 100, c['hi'] / 100)} "
            f"| {c['only_a']} / {c['only_b']} | {c['p']:.3g} | {seen} |"
        )
    return md, done


def _d2_text(d2: str, done: dict[tuple[str, str], dict[str, Any]]) -> str:
    """The D2 finding and the decision registered for it."""
    if d2 == "keep_third":
        return "sched256 is shown to beat q-drop256. The schedule keeps its third."
    if d2 == "drop_it":
        return "q-drop256 is shown to beat sched256. The schedule can drop the image after the opening."
    if d2 == "neither":
        c = done[("sched256", "q-drop256")]
        return (
            f"Neither is shown to beat the other. sched256 minus q-drop256 is {c['diff']:+.1f} points "
            f"{fmt_ci(c['lo'] / 100, c['hi'] / 100)}, and the recommendation stays with the third."
        )
    return "D2 is not read."


def _d3_text(d3: str, method: str | None) -> str:
    """The D3 finding and the decision registered for it."""
    return {
        "method_over_small": f"{method} is shown to beat the smaller image. We may propose {method} as a method.",
        "small_over_method": f"The smaller image is shown to beat {method}. We recommend resizing.",
        "not_shown": f"Neither {method} nor the smaller image is shown to beat the other. No method claim, and q-small "
        f"is reported beside {method}.",
        "budget_mismatch": f"One of {method} and the smaller image is shown to beat the other, but the winner saw the "
        "larger share of the image by more than the tolerance, so this is not read.",
        "no_method": "D1 shows no gain, so there is no method to compare the smaller image with.",
    }.get(d3, "D3 is not read.")


# ----------------------------------------------------------------------------- G31


def analyze_g31(runs: dict[str, Rows], g: dict[str, Any], **_: Any) -> tuple[str, dict[str, Any]]:
    """G31 (E031): D2 and D3, read only when the deciding arms and E025's reference runs are complete."""
    runs = {k.split("/", 1)[-1]: v for k, v in runs.items()}  # MathVerse runs arrive as "vd/<condition>"
    cap, tolerance = int(g["cap"]), float(g["share_tolerance"])  # D3's guard. D1 has its own, max_budget_gap
    n_test, n_dev = int(g["n_problems"]), int(g["n_dev"])
    folders = g.get("reference") or {}

    refs, opening, ref_bad = _references(folders, n_test)
    q, q_bad = _arms(Q_ARMS, runs, n_test, opening, _ids(refs["sched256"]) if "sched256" in refs else None)
    glm, glm_bad = _arms(G_ARMS, runs, n_dev, opening, None)
    bad = ref_bad + q_bad
    complete = not bad
    arms = {**refs, **q}

    # The same reading as E025's amendment 3. E025's limit on the gap between the budgets is also 0.01.
    d1 = read_d1(
        refs.get("sched256"),
        refs.get("fastv-matched"),
        refs.get("prompt-matched"),
        cap,
        float(g["max_budget_gap"]),
        complete=not ref_bad,
    )

    out: dict[str, Any] = {"gate/complete": complete, "gate/d1": d1["label"]}
    md = [
        "## G31: what does the schedule need? (E031)",
        "",
        (
            f'A trace counts as right only if it is right and at most {cap} tokens long. "a minus b" is shown when '
            "its 95 % CI is above 0 and McNemar p < 0.05."
        ),
        "",
        "Reference runs from E025, not rerun: "
        + ", ".join(f"{n} = {folders.get(r)}" for r, n in REFERENCES.items())
        + ".",
        "",
        "### Qwen3-VL-4B-Thinking (deciding)",
        "",
    ]
    md += _conditions(
        [(n, refs.get(n), " (E025)" if n in refs else " (E025, not used)") for n in REFERENCES.values()]
        + [(n, runs.get(n), "" if n in q else " (not used)") for n in Q_ARMS],
        cap,
        opening,
        out,
    )

    pair_md, done = _pairs(
        (("sched256", "q-drop256"), ("sched256", "q-small"), ("prompt-matched", "q-small")), arms, cap, out
    )
    md += ["", "### Paired differences (points)", ""] + pair_md
    md += [""] + d1_lines(d1, {"sched": "sched256", "matched": "fastv-matched", "prompt": "prompt-matched"}, cap)

    d2, d3, method, share_gap = "not_read", "not_read", METHOD.get(d1["label"]), None
    if complete:
        d2 = d2_label(done[("sched256", "q-drop256")])
        if method:
            small, ref = share_at(arms["q-small"], cap), share_at(arms[method], cap)
            share_gap = small - ref
            d3 = d3_label(compare(arms[method], arms["q-small"], cap), small, ref, tolerance)
        elif d1["label"] == "no_effect_shown":
            d3 = "no_method"
    out.update({"gate/d2": d2, "gate/d3": d3, "gate/method": method, "gate/share_gap": share_gap})

    md += [
        "",
        f"### D2, is any image needed after the opening: {d2}",
        "",
        _d2_text(d2, done),
        "",
        f"### D3, is a smaller image just as good: {d3}",
        "",
        _d3_text(d3, method),
    ]
    if share_gap is not None:
        md.append(
            f"\nMean visible share over the first {cap} steps: q-small {share_at(arms['q-small'], cap):.4f}, "
            f"{method} {share_at(arms[method], cap):.4f}, q-small minus {method} {share_gap:+.4f}. "
            f"Tolerance {tolerance:g}, checked only in the direction of the winner."
        )

    # GLM, reported only
    md += ["", "### GLM-4.1V-9B-Thinking (reported, never deciding)", ""]
    md += _conditions([(n, runs.get(n), "" if n in glm else " (not used)") for n in G_ARMS], cap, opening, out)
    g_pairs, g_done = _pairs((("g-sched256", "g-drop256"), ("g-sched256", "g-small")), glm, cap, out)
    md += [""] + g_pairs
    g_d2 = g_d3 = "not_read"
    if ("g-sched256", "g-drop256") in g_done:
        g_d2 = d2_label(g_done[("g-sched256", "g-drop256")])
    if ("g-sched256", "g-small") in g_done:
        g_d3 = d3_label(
            g_done[("g-sched256", "g-small")],
            share_at(glm["g-small"], cap),
            share_at(glm["g-sched256"], cap),
            tolerance,
        )
    out.update({"reported/glm_d2": g_d2, "reported/glm_d3": g_d3})
    md += ["", f"GLM, with the same rules and g-sched256 as the method: D2 {g_d2}, D3 {g_d3}."]
    if glm_bad:
        md.append("GLM arms not used: " + "; ".join(glm_bad) + ".")

    verdict = "readable" if complete else "incomplete"
    out.update({"gate/verdict": verdict, "gate/pass": complete})
    if bad:
        md += ["", "Incomplete: " + "; ".join(bad) + "."]
    md += [
        "",
        (
            "Rule (pre-registered): the gate passes when q-drop256, q-small and E025's reference runs are complete. "
            "D2 and D3 are findings and do not decide the pass."
        ),
        f"**Verdict: {verdict}** (gate/pass: {complete})",
    ]
    return "\n".join(md), out


ANALYZERS: dict[str, Callable] = {"G31": analyze_g31}
