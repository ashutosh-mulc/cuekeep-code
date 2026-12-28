"""G29 and G30 (E029, E030): VisionPulse (Xu et al., ICML 2026), a published per step pruning method.

G29 checks that the reimplementation behaves as the paper reports on ChartQA, one of the paper's benchmarks. It is
judged on VLMEvalKit's relaxed accuracy (the row field vlmeval_correct), as in the paper. VisionPulse must stay close
to the full model, and hiding the whole image from the same layers must cost a lot, so that staying close means
something. FastV is run and shown beside the paper's values but decides nothing, because this repo's FastV masks
attention and may not collapse as far as the paper's does.

G30 reads long MathVerse traces. It asks whether VisionPulse loses accuracy against the full model, whether choosing
the image tokens again at every step beats choosing them once at the same budget, and whether pruning the prompt
matters. Accuracy is read at a token cap, as in the other schedule analyses. G30 passing means that these
comparisons can be read, not that any method won.

Comparisons are paired by item. The GLM arms are reported and never decide. The thresholds come from the gate block
of the config and were registered in the experiment's README before any run."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .gate_stats import TOKEN_CAPS, fmt_ci, fmt_pct, wilson
from .schedule_analysis import compare, right_at

Rows = list[dict[str, Any]]  # gate_analysis imports this module, so its helpers are imported inside the functions

G29_Q = {
    "full": "q-full",
    "vp10": "q-vp10",
    "vp5": "q-vp5",
    "none": "q-none",
    "fastv10": "q-fastv10",
    "fastv5": "q-fastv5",
}
G29_G = {"full": "g-full", "vp10": "g-vp10", "none": "g-none", "fastv10": "g-fastv10"}
G29_DECIDING = ("full", "vp10", "vp5", "none")
# gate key, the two arms (first minus second), the threshold in the gate block and whether it is an upper limit
G29_CHECKS = (
    ("gate/c1_vp10_close_to_full", "full", "vp10", "vp10_max_loss_pts", True),
    ("gate/c2_vp5_close_to_full", "full", "vp5", "vp5_max_loss_pts", True),
    ("gate/c3_image_matters", "full", "none", "none_min_loss_pts", False),
)

G30_Q = {r: f"q-{r}" for r in ("full", "vp10", "vp5", "stepk", "oncek", "prefillk", "none", "dstpbudget")}
G30_G = {r: f"g-{r}" for r in ("full", "vp10", "stepk", "oncek", "prefillk", "none")}
G30_DECIDING = ("full", "vp10", "stepk", "oncek", "prefillk", "none")
BUDGET_ARMS = ("stepk", "oncek", "prefillk")
VP_ROLES = ("vp10", "vp5", "stepk")
FASTV_ROLES = ("oncek", "prefillk", "dstpbudget", "fastv10", "fastv5")
STEP_ROLES = ("vp10", "vp5", "stepk", "oncek", "none")  # hide from decode step 1 on, never in the prompt


def _r(x: float) -> float:
    """Round before comparing with a threshold, so that an exact boundary is not decided by rounding error."""
    return round(float(x), 9)


def _by_name(d: dict[str, Any] | None) -> dict[str, Any]:
    """MathVerse runs arrive keyed "vd/<condition>", other runs as "<condition>"."""
    return {k.split("/", 1)[-1]: v for k, v in (d or {}).items()}


def pruned_share(row: dict[str, Any]) -> float | None:
    """The share of image tokens a pruned step of this item could see. None if the row does not say."""
    if "vp_share" in row:
        return None if row["vp_share"] is None else float(row["vp_share"])
    if row.get("kind") == "image_off":
        return 0.0
    if row.get("kind") == "full":
        return 1.0
    if row.get("kept_tokens") is not None and row.get("visual_tokens"):
        return row["kept_tokens"] / row["visual_tokens"]
    return None


def _calls_per_step(rows: Rows) -> set[float]:
    """The masked attention calls per decode step of each item, which is the number of layers that were masked."""
    return {(r.get("masked_calls") or 0) / (r["output_tokens"] - 1) for r in rows if r.get("output_tokens", 0) > 1}


def _missing_fields(role: str, rows: Rows, need_vlmeval: bool) -> str | None:
    """Why the rows of one arm cannot be used, or None. An arm that was meant to hide image tokens and did not must
    never count, so the rows have to show that the mask was applied and that the budget was respected."""
    if need_vlmeval and any("vlmeval_correct" not in r for r in rows):
        return "rows have no vlmeval_correct"
    decoded = [r for r in rows if r.get("output_tokens", 0) > 1]  # a one token trace has no step to prune
    unmasked = any((r.get("masked_calls") or 0) < r["output_tokens"] - 1 for r in decoded)
    if role in VP_ROLES:
        if any("vp_share" not in r for r in rows):
            return "rows have no vp_share"
        pruned = [r for r in rows if r["vp_share"] is not None]
        if rows and not pruned:
            return "no item has a pruned step"
        if any(r["vp_share"] is None for r in decoded):
            return "some items have decode steps but no pruned step"
        if unmasked:
            return "the mask was never applied on some items, or not at every decode step"
        for r in pruned:
            n, top = r.get("visual_tokens"), r.get("vp_keep_max")
            if not n or top is None:
                return "rows have no visual_tokens or vp_keep_max"
            if r["vp_share"] * n > max(top * n, 1) + 0.5 + 1e-6 * n:  # vp_share is stored with 6 decimals
                return "some items kept more tokens than the budget allows"
    if role in FASTV_ROLES:
        if any(r.get("kept_tokens") is None or not r.get("visual_tokens") for r in rows):
            return "rows have no kept_tokens"
        if any(r["kept_tokens"] >= r["visual_tokens"] for r in rows):
            return "some items kept every image token"
    if role in FASTV_ROLES + ("none",) and unmasked:
        return "the mask was never applied on some items, or not at every decode step"
    if role in STEP_ROLES:
        depths = _calls_per_step(rows)
        if len(depths) > 1 or any(d != int(d) for d in depths):
            return "the number of masked layers differs between items or decode steps"
    return None


def _check_arms(
    arms: dict[str, str], runs: dict[str, Rows], n_want: int | None, need_vlmeval: bool
) -> tuple[dict[str, Rows], list[str]]:
    """(the arms that are complete, why the others are not). Complete means present, with every item exactly once
    and the fields the analysis needs, and the same items as the other arms."""
    good: dict[str, Rows] = {}
    bad: list[str] = []
    if n_want is None:
        return good, ["the gate block has no n_problems, so no arm can be called complete"]
    for role, name in arms.items():
        rows = runs.get(name)
        if rows is None:
            bad.append(f"{name} (missing)")
            continue
        ids = {r["id"] for r in rows}
        if len(rows) != int(n_want) or len(ids) != len(rows):
            bad.append(f"{name} ({len(ids)}/{n_want} items, {len(rows)} rows)")
            continue
        why = _missing_fields(role, rows, need_vlmeval)
        if why:
            bad.append(f"{name} ({why})")
            continue
        good[role] = rows
    if len({frozenset(r["id"] for r in v) for v in good.values()}) > 1:
        bad.append("the conditions cover different items")
    return good, bad


def _diff_line(name: str, c: dict[str, Any], note: str = "") -> str:
    return (
        f"| {name} | {c['n']} | {c['diff']:+.1f} {fmt_ci(c['lo'] / 100, c['hi'] / 100)} "
        f"| {c['only_a']} / {c['only_b']} | {c['p']:.3g} | {note} |"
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


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _num(x: float | None, spec: str = ".3f") -> str:
    return "n/a" if x is None else format(x, spec)


DIFF_HEAD = [
    "| comparison | n | difference in points [95 % CI] | gained / lost | McNemar p | |",
    "|---|---|---|---|---|---|",
]


# ----------------------------------------------------------------------------- G29: the reimplementation check


def _vlmeval(row: dict[str, Any], cap: int) -> bool:
    return bool(row["vlmeval_correct"])


def _first_pruned_layer(role: str, name: str, rows: Rows, dirs: dict[str, Any], registered: int) -> int | None:
    """The first layer at which a G29 arm hid tokens, or None for the full model."""
    if role == "full":
        return None
    if rows and rows[0].get("vp_start_layer") is not None:
        return int(rows[0]["vp_start_layer"])
    return _start_layer(role, name, dirs, registered)


def _unlike(
    names: dict[str, str], good: dict[str, Rows], roles: tuple[str, ...], dirs: dict[str, Any], anchor: int
) -> list[str]:
    """Why these pruned arms of one family cannot be compared. They should differ in which tokens are hidden, so
    they must hide from the same layer on, and the arms without prompt pruning must mask as many layers."""
    have = [r for r in roles if r in good]
    listed = ", ".join(names[r] for r in have)
    why = []
    layers = {_first_pruned_layer(r, names[r], good[r], dirs, anchor) for r in have}
    if len(layers) > 1:
        why.append(f"{listed} do not start pruning at the same layer ({sorted(layers)})")
    depths = set().union(*(_calls_per_step(good[r]) for r in have if r in STEP_ROLES))
    if len(depths) > 1:
        why.append(f"{listed} do not mask the same number of layers ({sorted(depths)})")
    return why


def _g29_table(
    arms: dict[str, str],
    runs: dict[str, Rows],
    paper: dict[str, Any],
    layers: dict[str, Any],
    out: dict[str, Any],
    used: dict[str, Rows],
) -> list[str]:
    """One family's arms: accuracy, trace length and budget, beside the paper's values when it has them."""
    md = [
        (
            "| condition | n | accuracy % [95 % CI] | paper % | mean tokens | paper tokens | hit cap % | kept share "
            "| mean visual mass | first pruned layer | this repo's scorer % |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for role, name in arms.items():
        rows = runs.get(name)
        if not rows:
            md.append(f"| {name} | missing |" + " |" * 9)
            continue
        n = len(rows)
        have = [r for r in rows if "vlmeval_correct" in r]
        k = sum(bool(r["vlmeval_correct"]) for r in have)
        acc = k / len(have) if have else float("nan")
        lo, hi = wilson(k, len(have))
        toks = sum(r["output_tokens"] for r in rows) / n
        cap = sum(bool(r["hit_cap"]) for r in rows) / n
        share = _mean([s for s in (pruned_share(r) for r in rows) if s is not None])
        mass = _mean([r["vp_mass_mean"] for r in rows if r.get("vp_mass_mean") is not None])
        lenient = sum(bool(r["correct"]) for r in rows) / n
        ref = paper.get(role) if paper else None
        layer = layers.get(role)
        label = name if role in used else f"{name} (not used)"
        md.append(
            f"| {label} | {n} | {fmt_pct(acc)} {fmt_ci(lo, hi)} | {ref[0] if ref else ''} | {toks:.0f} "
            f"| {ref[1] if ref else ''} | {fmt_pct(cap)} | {_num(share)} | {_num(mass)} "
            f"| {'' if layer is None else layer} | {fmt_pct(lenient)} |"
        )
        out.update(
            {
                f"{name}/vlmeval_accuracy": acc if have else None,
                f"{name}/mean_output_tokens": toks,
                f"{name}/hit_cap_rate": cap,
                f"{name}/mean_share": share,
                f"{name}/mean_mass": mass,
            }
        )
    return md


def analyze_g29(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G29 (E029): VisionPulse must keep close to the full model on ChartQA, as in the paper, where hiding the whole
    image from the same layers costs a lot."""
    runs, dirs = _by_name(runs), _by_name(dirs)
    n_want = g.get("n_problems")
    registered, fallback = int(g["start_layer"]), int(g["rescue_layer"])
    deciding = {r: G29_Q[r] for r in G29_DECIDING}
    good, bad = _check_arms(deciding, runs, n_want, need_vlmeval=True)
    fastv, not_used = _check_arms({r: G29_Q[r] for r in ("fastv10", "fastv5")}, runs, n_want, need_vlmeval=True)
    layers = {r: _first_pruned_layer(r, n, runs.get(n) or [], dirs, registered) for r, n in G29_Q.items()}
    same = {frozenset(x["id"] for x in v) for v in good.values()}
    other = [r for r, v in fastv.items() if same and frozenset(x["id"] for x in v) not in same]
    not_used += [f"{G29_Q[r]} (covers other items)" for r in other]
    fastv = {k: v for k, v in fastv.items() if k not in other}
    used = {layers[r] for r in ("vp10", "vp5", "none") if r in good}
    bad += _unlike(G29_Q, good, ("vp10", "vp5", "none"), dirs, registered)
    if len(used) == 1 and not used <= {registered, fallback}:
        bad.append(
            f"pruning starts at layer {min(used)}, which is neither the registered {registered} nor the "
            f"rescue's {fallback}"
        )
    rescue = used == {fallback}

    paper = g.get("paper") or {}
    out: dict[str, Any] = {"gate/complete": not bad, "gate/rescue": rescue}
    md = [
        "## G29: does the VisionPulse reimplementation behave as the paper reports on ChartQA? (E029)",
        "",
        (
            "Accuracy is VLMEvalKit's relaxed accuracy on the whole answer. The paper's numbers are from the full test "
            "set of Qwen3-VL-Thinking-4B, so with a sample this size only large differences mean anything."
        ),
        "",
    ]
    if rescue:
        md += [
            (
                f"**This is a rescue run:** pruning starts at layer {min(used)}, not at the registered layer "
                f"{registered}."
            ),
            "",
        ]
    md += ["### Qwen3-VL-4B-Thinking (deciding)", ""]
    md += _g29_table(G29_Q, runs, paper, layers, out, {**good, **fastv})
    g_good, g_bad = _check_arms({r: n for r, n in G29_G.items() if runs.get(n)}, runs, n_want, need_vlmeval=True)
    g_mixed = _unlike(G29_G, g_good, ("vp10", "none"), dirs, registered)
    g_layers = {
        r: _first_pruned_layer(r, n, runs.get(n) or [], dirs, registered) if runs.get(n) else None
        for r, n in G29_G.items()
    }
    md += ["", "### GLM-4.1V-9B-Thinking (reported, the paper has no value for it)", ""]
    md += _g29_table(G29_G, runs, {}, g_layers, out, g_good)
    if g_bad:
        md.append("\nGLM arms not used: " + "; ".join(g_bad) + ".")
    if g_mixed:
        md.append("\nGLM arms do not compare: " + "; ".join(g_mixed) + ".")

    md += ["", "### Paired differences (points)", ""] + DIFF_HEAD
    big = 10**9  # no token cap: every finished or unfinished trace counts
    for fam, arms, have in (("q", G29_Q, {**good, **fastv}), ("g", G29_G, g_good)):
        for a, b in (("full", "vp10"), ("full", "vp5"), ("full", "none"), ("vp10", "fastv10"), ("vp5", "fastv5")):
            if a in have and b in have and {r["id"] for r in have[a]} == {r["id"] for r in have[b]}:
                c = compare(have[a], have[b], big, _vlmeval)
                _put(out, f"{arms[a]}-{arms[b]}", c)
                note = "reported" if fam == "g" or b.startswith("fastv") else ""
                md.append(_diff_line(f"{arms[a]} minus {arms[b]}", c, note))
    if paper:
        md += [
            "",
            "The paper's gaps over FastV are " + f"{paper['vp10'][0] - paper['fastv10'][0]:.1f} points at "
            f"10 % and {paper['vp5'][0] - paper['fastv5'][0]:.1f} at 5 %. They decide nothing here.",
        ]
    if not_used:
        md.append("FastV arms not used: " + "; ".join(not_used) + ".")

    md += ["", "### Registered checks (point estimates)", ""]
    met: dict[str, bool | None] = {}
    for key, a, b, thr, upper in G29_CHECKS:
        limit = float(g[thr])
        rule = f"{G29_Q[a]} minus {G29_Q[b]} {'at most' if upper else 'at least'} {limit:g} points"
        if a not in good or b not in good or f"{G29_Q[a]}-{G29_Q[b]}/points" not in out:
            out[key] = met[key] = None
            md.append(f"- {rule}: not evaluated")
            continue
        d = _r(out[f"{G29_Q[a]}-{G29_Q[b]}/points"])
        ok = d <= limit if upper else d >= limit
        out[key] = met[key] = ok
        md.append(f"- {rule}: {d:+.1f}, {'met' if ok else 'not met'}")
    close = met.get("gate/c1_vp10_close_to_full") and met.get("gate/c2_vp5_close_to_full")
    if bad:
        verdict = "incomplete"
    elif not close:
        verdict = "does_not_replicate"
    elif not met.get("gate/c3_image_matters"):
        verdict = "uninformative"
    else:
        verdict = "replicates"
    passed = verdict == "replicates"
    out["gate/verdict"], out["gate/pass"] = verdict, passed
    if bad:
        md += ["", "Incomplete: " + "; ".join(bad) + "."]
    elif verdict == "does_not_replicate":
        md += [
            "",
            "This was the registered rescue, so the human decides."
            if rescue
            else "Registered next step: one rerun with pruning from layer 18 and ranking at layer 17 (see the README), "
            "then the human decides.",
        ]
    elif verdict == "uninformative":
        md += [
            "",
            (
                "Hiding the image from the pruned layers costs little here, so staying close to the full model says "
                "nothing about the selection. The human decides."
            ),
        ]
    elif rescue:
        md += ["", "It passed with the rescue layers. E030 then takes them, as its README says."]
    md += ["", f"**Verdict: {verdict}** (gate/pass: {passed})"]
    return "\n".join(md), out


# ----------------------------------------------------------------------------- G30: per step choice on long traces


def label_loss(c: dict[str, Any], g: dict[str, Any]) -> str:
    """Q1, full minus VisionPulse: "loses", else "keeps", else "unresolved", checked in that order."""
    if c["lo"] > float(g["loses_ci_low_pts"]):
        return "loses"
    if c["hi"] < float(g["keeps_ci_high_pts"]):
        return "keeps"
    return "unresolved"


def label_sign(c: dict[str, Any], alpha: float) -> str:
    """Q2 and Q3: "helps" or "hurts" when the interval excludes 0 and McNemar's test agrees, else "unresolved"."""
    if c["lo"] > 0 and c["p"] < alpha:
        return "helps"
    if c["hi"] < 0 and c["p"] < alpha:
        return "hurts"
    return "unresolved"


def _start_layer(role: str, name: str, dirs: dict[str, Any], anchor: int) -> int:
    """The first layer at which this arm hides tokens, from the run's own config when it is there."""
    from ..tracking.run import read_json

    spec = (read_json(Path(dirs[name]) / "run_config.json") or {}).get("condition", {}) if name in dirs else {}
    for key in ("start_layer", "k_layer", "from_layer"):
        if spec.get(key) is not None:
            return int(spec[key])
    return 2 if role == "dstpbudget" else anchor


def _g30_arms(
    family: str,
    arms: dict[str, str],
    runs: dict[str, Rows],
    dirs: dict[str, Any],
    g: dict[str, Any],
    out: dict[str, Any],
) -> list[str]:
    """Accuracy by cap, trace length and visible share of one family's arms."""
    cap = int(g["cap"])
    layers = g["layers"][family]
    total, anchor = int(layers["total"]), int(layers["anchor"])
    caps = sorted({c for c in TOKEN_CAPS if c in (4096, 16384)} | {cap})
    md = [
        "| condition | n | "
        + " | ".join(f"accuracy % at {c}" for c in caps)
        + f" | mean tokens | over {cap} % | hit cap % | share at pruned layers | share over all layers |",
        "|---|---|" + "---|" * (len(caps) + 5),
    ]
    for role, name in arms.items():
        rows = runs.get(name)
        if not rows:
            md.append(f"| {name} | missing |" + " |" * (len(caps) + 5))
            continue
        n = len(rows)
        acc = {c: sum(right_at(r, c) for r in rows) / n for c in caps}
        toks = sum(r["output_tokens"] for r in rows) / n
        over = sum(r["output_tokens"] > cap for r in rows) / n
        hit = sum(bool(r["hit_cap"]) for r in rows) / n
        share = _mean([s for s in (pruned_share(r) for r in rows) if s is not None])
        l0 = _first_pruned_layer(role, name, rows, dirs, anchor) or 0
        all_layers = None if share is None else (l0 + (total - l0) * share) / total
        md.append(
            f"| {name} | {n} | "
            + " | ".join(fmt_pct(acc[c]) for c in caps)
            + f" | {toks:.0f} | {fmt_pct(over)} | {fmt_pct(hit)} | {_num(share)} | {_num(all_layers)} |"
        )
        out.update(
            {
                f"{name}/accuracy": acc[cap],
                f"{name}/mean_output_tokens": toks,
                f"{name}/over_cap_rate": over,
                f"{name}/share": share,
                f"{name}/share_all_layers": all_layers,
            }
        )
    return md


def _budgets(
    arms: dict[str, str], good: dict[str, Rows], tol: float, out: dict[str, Any]
) -> tuple[bool | None, list[str]]:
    """Whether stepk, oncek and prefillk kept the same mean share as vp10, on the items where vp10 pruned a step.
    None if it cannot be checked."""
    md: list[str] = []
    if "vp10" not in good or any(a not in good for a in BUDGET_ARMS):
        return None, md
    ref = {r["id"]: pruned_share(r) for r in good["vp10"]}
    ok = True
    for a in BUDGET_ARMS:
        other = {r["id"]: pruned_share(r) for r in good[a]}
        ids = [i for i, s in ref.items() if s is not None and other.get(i) is not None]
        if not ids:
            return None, md
        gap = _mean([other[i] for i in ids]) - _mean([ref[i] for i in ids])
        out[f"{arms[a]}/budget_gap"] = gap
        fine = _r(abs(gap)) <= tol
        ok = ok and fine
        md.append(
            f"- {arms[a]} minus {arms['vp10']}, mean kept share: {gap:+.4f}"
            + ("" if fine else " (**above the limit**)")
        )
    return ok, md


def _g30_pairs(
    family: str, arms: dict[str, str], good: dict[str, Rows], g: dict[str, Any], out: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """The paired differences of one family and its labels Q1 to Q3."""
    cap, alpha = int(g["cap"]), float(g["alpha"])
    md = list(DIFF_HEAD)
    done: dict[str, Any] = {}
    plan = (
        ("q1", "full", "vp10", "Q1"),
        ("q2", "stepk", "oncek", "Q2"),
        ("q3", "oncek", "prefillk", "Q3"),
        ("valid", "full", "none", "validity"),
        (None, "vp10", "stepk", "reported"),
        (None, "vp10", "oncek", "reported"),
        (None, "full", "vp5", "reported"),
        (None, "vp10", "dstpbudget", "reported"),
    )
    for key, a, b, note in plan:
        if a not in good or b not in good:
            continue
        c = compare(good[a], good[b], cap)
        _put(out, f"{arms[a]}-{arms[b]}", c)
        if key:
            done[key] = c
        md.append(_diff_line(f"{arms[a]} minus {arms[b]}", c, note))
    labels = {
        "q1": label_loss(done["q1"], g) if "q1" in done else "incomplete",
        "q2": label_sign(done["q2"], alpha) if "q2" in done else "incomplete",
        "q3": label_sign(done["q3"], alpha) if "q3" in done else "incomplete",
    }
    valid = (done["valid"]["lo"] > 0) if "valid" in done else None
    return md, {**labels, "valid": valid}


def _extra_runs(g: dict[str, Any], good: dict[str, Rows], out: dict[str, Any]) -> list[str]:
    """Earlier runs on the same problems (E025), compared on the common ids. Exploratory, never deciding."""
    from ..tracking import resolve_path
    from ..tracking.run import read_json
    from .gate_analysis import load_rows

    extra = g.get("extra_runs") or {}
    if not extra:
        return []
    cap = int(g["cap"])
    md = [
        "",
        "### Earlier runs on the common problems (exploratory, not decided by any rule)",
        "",
        "| earlier run | common problems | its accuracy % | q-vp10 % | q-vp10 minus it, points [95 % CI] | q-full % |",
        "|---|---|---|---|---|---|",
    ]
    for label, folder in extra.items():
        d = resolve_path(folder)
        if not (d / "results.jsonl").exists() or (read_json(d / "meta.json") or {}).get("status") != "ok":
            md.append(f"| {label} | not found or not finished | | | | |")
            continue
        rows = load_rows(d)
        by_id = {r["id"] for r in rows}
        cells = []
        for role in ("vp10", "full"):
            mine = [r for r in good.get(role, []) if r["id"] in by_id]
            cells.append((mine, _mean([float(right_at(r, cap)) for r in mine])))
        (vp, vp_acc), (_, full_acc) = cells
        if not vp:
            md.append(f"| {label} | no common problems with q-vp10 | | | | |")
            continue
        ids = {r["id"] for r in vp}
        theirs = [r for r in rows if r["id"] in ids]
        acc = _mean([float(right_at(r, cap)) for r in theirs])
        c = compare(vp, theirs, cap)
        _put(out, f"q-vp10-{label}", c)
        out[f"{label}/accuracy_common"] = acc
        md.append(
            f"| {label} | {len(ids)} | {fmt_pct(acc)} | {fmt_pct(vp_acc)} "
            f"| {c['diff']:+.1f} {fmt_ci(c['lo'] / 100, c['hi'] / 100)} "
            f"| {'n/a' if full_acc is None else fmt_pct(full_acc)} |"
        )
    return md


def analyze_g30(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """G30 (E030): VisionPulse on long reasoning traces, and per step choice against choosing once."""
    runs, dirs = _by_name(runs), _by_name(dirs)
    n_want, cap = g.get("n_problems"), int(g["cap"])
    deciding = {r: G30_Q[r] for r in G30_DECIDING}
    good, bad = _check_arms(deciding, runs, n_want, need_vlmeval=False)
    reported, not_used = _check_arms({r: G30_Q[r] for r in ("vp5", "dstpbudget")}, runs, n_want, need_vlmeval=False)
    same = {frozenset(r["id"] for r in v) for v in good.values()}
    other = [r for r, v in reported.items() if same and frozenset(x["id"] for x in v) not in same]
    not_used += [f"{G30_Q[r]} (covers other items)" for r in other]
    reported = {k: v for k, v in reported.items() if k not in other}
    anchor = int(g["layers"]["q"]["anchor"])
    bad += _unlike(G30_Q, good, ("vp10", "stepk", "oncek", "prefillk", "none"), dirs, anchor)
    if "vp5" in reported and _unlike(G30_Q, {**good, **reported}, ("vp10", "vp5"), dirs, anchor):
        del reported["vp5"]
        not_used.append("q-vp5 (masks other layers than q-vp10)")
    out: dict[str, Any] = {"gate/complete": not bad}
    md = [
        "## G30: VisionPulse on long reasoning traces (E030)",
        "",
        f"A trace counts as right only if it is right and at most {cap} tokens long.",
        "",
        "### Qwen3-VL-4B-Thinking (deciding)",
        "",
    ]
    md += _g30_arms("q", G30_Q, runs, dirs, g, out)

    pair_md, res = _g30_pairs("q", G30_Q, {**good, **reported}, g, out)
    md += ["", f"### Paired differences at {cap} tokens", ""] + pair_md

    budgets_ok, budget_md = _budgets(G30_Q, good, float(g["budget_tolerance"]), out)
    md += ["", f"### Budgets (limit {float(g['budget_tolerance']):g})", ""] + (budget_md or ["Not checked."])
    valid = res["valid"]
    if bad:
        verdict = "incomplete"
    elif not valid:
        verdict = "no_room"
    elif not budgets_ok:
        verdict = "budget_mismatch"
    else:
        verdict = "readable"
    passed = verdict == "readable"
    out.update(
        {
            "gate/q1": res["q1"],
            "gate/q2": res["q2"],
            "gate/q3": res["q3"],
            "gate/valid": valid,
            "gate/budgets_ok": budgets_ok,
            "gate/verdict": verdict,
            "gate/pass": passed,
        }
    )

    g_runs = {r: runs[n] for r, n in G30_G.items() if n in runs}
    g_good, g_bad = _check_arms({r: G30_G[r] for r in g_runs}, runs, n_want, need_vlmeval=False)
    md += ["", "### GLM-4.1V-9B-Thinking (reported, never deciding)", ""]
    md += _g30_arms("g", G30_G, runs, dirs, g, out)
    g_pairs, g_res = _g30_pairs("g", G30_G, g_good, g, out)
    md += [""] + g_pairs
    g_budgets, g_budget_md = _budgets(G30_G, g_good, float(g["budget_tolerance"]), out)
    g_mixed = _unlike(
        G30_G, g_good, ("vp10", "stepk", "oncek", "prefillk", "none"), dirs, int(g["layers"]["g"]["anchor"])
    )
    if g_mixed:  # arms that mask other layers give no label
        g_res, g_budgets = {"q1": "incomplete", "q2": "incomplete", "q3": "incomplete", "valid": None}, None
    out.update(
        {
            "reported/glm_q1": g_res["q1"],
            "reported/glm_q2": g_res["q2"],
            "reported/glm_q3": g_res["q3"],
            "reported/glm_valid": g_res["valid"],
            "reported/glm_budgets_ok": g_budgets,
        }
    )
    md += [
        "",
        (
            f"GLM labels: Q1 {g_res['q1']}, Q2 {g_res['q2']}, Q3 {g_res['q3']}, image needed "
            f"{g_res['valid']}, budgets matched {g_budgets}."
        ),
    ] + g_budget_md
    if g_bad:
        md.append("GLM arms not used: " + "; ".join(g_bad) + ".")
    if g_mixed:
        md.append("GLM arms do not compare: " + "; ".join(g_mixed) + ".")

    md += _extra_runs(g, good, out)

    md += [
        "",
        "### Verdict",
        "",
        (
            f"- Q1, q-full minus q-vp10: **{res['q1']}** (loses if the interval's lower end is above "
            f"{float(g['loses_ci_low_pts']):g} points, else keeps if the upper end is below "
            f"{float(g['keeps_ci_high_pts']):g})."
        ),
        f"- Q2, q-stepk minus q-oncek (choosing at every step against choosing once): **{res['q2']}**.",
        f"- Q3, q-oncek minus q-prefillk (leaving the prompt whole): **{res['q3']}**.",
        f"- Hiding the image from the pruned layers on costs accuracy: {valid}. Budgets matched: {budgets_ok}.",
    ]
    if not_used:
        md.append("- Reported arms not used: " + "; ".join(not_used) + ".")
    if bad:
        md.append("- Incomplete: " + "; ".join(bad) + ".")
    if not passed:
        md.append(f"\nThe gate did not pass ({verdict}), so the labels above are not findings.")
    md.append(f"\n**Verdict: {verdict}** (gate/pass: {passed})")
    return "\n".join(md), out


ANALYZERS: dict[str, Callable] = {"G29": analyze_g29, "G30": analyze_g30}
