"""G28 (E028): is grounding frozen at the prompt because of the benchmark, or does it depend on the model?

A box is one model on one benchmark. Its cost is the accuracy with the whole image minus the accuracy with the image
hidden from every generated token, paired by item. The cost is labelled large, small or unclear from its 95 % CI, and
the verdict reads the labels of the four Qwen boxes in the registered order. GLM's boxes are reported only.

An answer counts only if the trace finished. A thinking model that is cut off has no answer, and an Instruct trace
that is cut off must not be scored on a letter in its unfinished reasoning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .gate_stats import discordant, paired_diff

Rows = list[dict[str, Any]]
BENCHMARKS = ("mmstar", "mathverse")
VIEWS = ("full", "img0", "blank")
N_BOOT = 10000


def solved(row: dict[str, Any]) -> bool:
    return bool(row["correct"]) and not row["hit_cap"]


def label(lo: float, hi: float, g: dict[str, Any]) -> str:
    """The registered label of a cost from its 95 % CI in points."""
    if lo > float(g["large_above"]):
        return "large"
    if hi < float(g["small_below"]):
        return "small"
    return "unclear"


def verdict(labels: dict[tuple[str, str], str]) -> str:
    """The registered reading order. `labels` holds the four boxes of the deciding family, by (model, benchmark)."""
    if labels[("qi", "mmstar")] != "small" or labels[("qt", "mathverse")] != "large":
        return "setup"
    bench, model = labels[("qi", "mathverse")], labels[("qt", "mmstar")]
    if "unclear" in (bench, model):
        return "unclear"
    return {
        ("large", "small"): "benchmark",
        ("small", "large"): "model",
        ("large", "large"): "either",
        ("small", "small"): "both",
    }[(bench, model)]


def _box(views: dict[str, Rows], keep=None) -> dict[str, np.ndarray]:
    """0/1 arrays of the box's views over the items every present view has, in the order of `full`."""
    by = {v: {r["id"]: r for r in rows if keep is None or keep(r)} for v, rows in views.items()}
    ids = [i for i in by["full"] if all(i in d for d in by.values())]
    return {"ids": ids, **{v: np.array([solved(d[i]) for i in ids], dtype=float) for v, d in by.items()}}


def _cost(b: dict[str, Any], g: dict[str, Any]) -> dict[str, Any]:
    d, dc = paired_diff(b["full"], b["img0"], n_boot=N_BOOT), discordant(b["full"] > 0, b["img0"] > 0)
    lo, hi = 100 * d["lo"], 100 * d["hi"]
    return {
        "n": d["n"],
        "points": round(100 * d["diff"], 6),
        "ci": [lo, hi],
        "lost": dc["only_a"],
        "gained": dc["only_b"],
        "p": dc["mcnemar_p"],
        "label": label(lo, hi, g),
    }


def _contrast(a: np.ndarray, b: np.ndarray, paired: bool, seed: int = 0) -> tuple[float, float, float]:
    """mean(a) - mean(b) in points with a bootstrap CI. Items are resampled together only if they are the same items."""
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    ib = ia if paired else rng.integers(0, len(b), size=(N_BOOT, len(b)))
    boots = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return 100 * float(a.mean() - b.mean()), 100 * float(lo), 100 * float(hi)


def _prompt_share(b: dict[str, Any], seed: int = 0) -> tuple[float, float, float] | None:
    """(img0 - blank) / (full - blank): the part of the image's gain that the prompt already secures. None if the image
    gives no gain. Resamples without a gain are left out of the CI."""
    f, h, z = b["full"], b["img0"], b["blank"]
    if f.mean() - z.mean() <= 0:
        return None
    ix = np.random.default_rng(seed).integers(0, len(f), size=(N_BOOT, len(f)))
    den = f[ix].mean(axis=1) - z[ix].mean(axis=1)
    ok = den > 0
    lo, hi = np.quantile((h[ix].mean(axis=1) - z[ix].mean(axis=1))[ok] / den[ok], [0.025, 0.975])
    return float((h.mean() - z.mean()) / (f.mean() - z.mean())), float(lo), float(hi)


def _examples(name: str, views: dict[str, Rows], dirs: dict[str, Path], k: int = 5) -> list[str]:
    """The first k flips in each direction, in sample order. Picked by rule, so none is left out for not fitting."""
    from ..tracking.records import read_jsonl_gz

    text: dict[str, dict[str, str]] = {}
    for v in ("full", "img0"):
        p = Path(dirs[v]) / "outputs.jsonl.gz" if v in dirs else None
        text[v] = {o["id"]: o["text"] for o in read_jsonl_gz(p)[0]} if p is not None and p.exists() else {}
    hid = {r["id"]: r for r in views["img0"]}
    pairs = [(r, hid[r["id"]]) for r in views["full"] if r["id"] in hid]
    out = [f"## {name}", ""]
    for title, first, second in (
        ("right to wrong when the image is hidden", True, False),
        ("wrong to right when the image is hidden", False, True),
    ):
        hits = [(a, b) for a, b in pairs if solved(a) is first and solved(b) is second]
        out += [f"### {title}: the first {min(k, len(hits))} of {len(hits)}", ""]
        for a, b in hits[:k]:
            out.append(f"- **{a['id']}**, gold `{a['gold']}`")
            for v, r in (("whole image", a), ("hidden", b)):
                end = text["full" if r is a else "img0"].get(r["id"], r.get("prediction") or "")[-600:]
                out += [
                    f"  - {v}: answer `{r.get('extracted_answer')}`, {r['output_tokens']} tokens"
                    + (", cut off" if r["hit_cap"] else ""),
                    "",
                    "    ~~~text",
                    *("    " + s for s in end.replace("~~~", "~ ~ ~").splitlines()),
                    "    ~~~",
                    "",
                ]
    return out


def analyze_g28(
    runs: dict[str, Rows], g: dict[str, Any], dirs: dict[str, Path] | None = None, **_: Any
) -> tuple[str, dict[str, Any]]:
    """The labels of all boxes, the registered verdict, and the numbers that are reported beside it."""
    from .gate_analysis import _cond_table

    short = lambda d: {k.split("/", 1)[-1]: v for k, v in (d or {}).items()}
    runs, dirs = short(runs), short(dirs)
    names, n_want = g["models"], int(g["n_items"])
    boxes: dict[tuple[str, str], dict[str, Rows]] = {
        (m, b): {v: runs[f"{m}-{b}-{v}"] for v in VIEWS if f"{m}-{b}-{v}" in runs} for m in names for b in BENCHMARKS
    }
    bad = []
    for (m, b), views in boxes.items():
        if m not in g["deciding"]:
            continue
        bad += [
            f"{m}-{b}-{v} ({len(views[v])}/{n_want})" if v in views else f"{m}-{b}-{v} (missing)"
            for v in VIEWS
            if len(views.get(v, [])) != n_want
        ]
    for b in BENCHMARKS:
        if (
            len({frozenset(r["id"] for r in rows) for (m, b2), vs in boxes.items() if b2 == b for rows in vs.values()})
            > 1
        ):
            bad.append(f"{b}: the conditions cover different items")
    out: dict[str, Any] = {"gate/complete": not bad}
    md = [
        "## G28: is grounding frozen at the prompt? Benchmark or model (E028)",
        "",
        (
            "Cost = accuracy with the whole image − accuracy with the image hidden from every generated token. A trace that "
            "reaches the token cap counts as wrong, for every model."
        ),
        "",
        "| box | n | full % | hidden % | gray % | cost, points [95 % CI] | lost / gained | McNemar p | label |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    arr, costs = {}, {}
    pct = lambda x: f"{100 * x.mean():.1f}"
    for key, views in boxes.items():
        if not {"full", "img0"} <= set(views):
            continue
        a, name = _box(views), f"{key[0]}-{key[1]}"
        if not a["ids"]:
            continue
        c = costs[key] = _cost(a, g)
        arr[key] = a
        out.update({f"{name}/{k}": v for k, v in c.items()})
        md.append(
            f"| {names[key[0]]}, {key[1]} | {c['n']} | {pct(a['full'])} | {pct(a['img0'])} | "
            f"{pct(a['blank']) if 'blank' in a else '—'} | {c['points']:+.1f} [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}] | "
            f"{c['lost']} / {c['gained']} | {c['p']:.3g} | **{c['label']}** |"
        )

    md += ["", "### Direct contrasts of the costs (reported)", "", "| contrast | points [95 % CI] |", "|---|---|"]
    diff = {k: a["full"] - a["img0"] for k, a in arr.items()}

    def contrast(name: str, a: tuple[str, str], b: tuple[str, str], paired: bool) -> None:
        if a not in arr or b not in arr or (paired and arr[a]["ids"] != arr[b]["ids"]):
            return
        d, lo, hi = _contrast(diff[a], diff[b], paired)
        out[f"contrast/{a[0]}-{a[1]}_minus_{b[0]}-{b[1]}"] = [d, lo, hi]
        md.append(f"| {name} | {d:+.1f} [{lo:.1f}, {hi:.1f}] |")

    contrast("Instruct: MathVerse − MMStar", ("qi", "mathverse"), ("qi", "mmstar"), False)
    contrast("Thinking: MathVerse − MMStar", ("qt", "mathverse"), ("qt", "mmstar"), False)
    contrast("MMStar: Thinking − Instruct", ("qt", "mmstar"), ("qi", "mmstar"), True)
    contrast("MathVerse: Thinking − Instruct", ("qt", "mathverse"), ("qi", "mathverse"), True)

    md += [
        "",
        "### MathVerse's multiple choice items alone (reported)",
        "",
        "MMStar is all multiple choice.",
        "",
        "| box | n | cost, points [95 % CI] | label | label on all items |",
        "|---|---|---|---|---|",
    ]
    changed = []
    for key in [k for k in costs if k[1] == "mathverse"]:
        a = _box(boxes[key], keep=lambda r: r.get("question_type") == "multi-choice")
        if not a["ids"]:
            continue
        c = _cost(a, g)
        out[f"{key[0]}-{key[1]}/multi_choice"] = c
        if c["label"] != costs[key]["label"]:
            changed.append(names[key[0]])
        md.append(
            f"| {names[key[0]]} | {c['n']} | {c['points']:+.1f} [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}] | {c['label']} | "
            f"{costs[key]['label']} |"
        )
    out["gate/flag_format"] = bool(changed)
    if changed:
        md.append(
            f"\n**Flag:** the label changes for {', '.join(changed)}, so answer format may explain part of it. Fewer "
            "items also widen the interval, so read the numbers and not only the label."
        )

    md += [
        "",
        "### Share of the image's gain that the prompt already secures (reported)",
        "",
        "(hidden − gray) / (full − gray).",
        "",
        "| box | share [95 % CI] |",
        "|---|---|",
    ]
    for key, a in arr.items():
        s = _prompt_share(a) if "blank" in a else None
        out[f"{key[0]}-{key[1]}/prompt_share"] = s
        md.append(
            f"| {names[key[0]]}, {key[1]} | "
            + ("no gain from the image |" if s is None else f"{s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] |")
        )

    groups = sorted(
        {
            r["category"]
            for (m, b), vs in boxes.items()
            if b == "mmstar"
            for r in vs.get("full", [])
            if r.get("category")
        }
    )
    if groups:
        cols = [k for k in costs if k[1] == "mmstar"]
        md += [
            "",
            "### Cost by MMStar category, points (n) (reported)",
            "",
            "| category | " + " | ".join(names[k[0]] for k in cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for q in groups:
            cells = []
            for k in cols:
                a = _box(boxes[k], keep=lambda r: r.get("category") == q)
                cells.append(f"{100 * (a['full'] - a['img0']).mean():+.1f} ({len(a['ids'])})" if a["ids"] else "—")
            md.append(f"| {q} | " + " | ".join(cells) + " |")

    md.append("")
    for (m, b), views in boxes.items():
        if "full" in views:
            tidy = {f"{m}-{b}-{v}": [{**r, "correct": solved(r)} for r in rows] for v, rows in views.items()}
            tab, _stats = _cond_table(f"{names[m]} on {b}", tidy, list(tidy), f"{m}-{b}-full")
            md.append(tab)

    rule = (
        f"a cost is large if its 95 % CI is wholly above {g['large_above']} points, small if wholly below "
        f"{g['small_below']}, else unclear. `setup` unless Instruct on MMStar is small and Thinking on MathVerse is large. "
        "Then Instruct on MathVerse / Thinking on MMStar: large / small `benchmark`, small / large `model`, large / large "
        "`either`, small / small `both`, any unclear `unclear`. Passes on the first four."
    )
    if bad:
        md.append("Incomplete: " + "; ".join(bad) + ".")
        v = "incomplete"
    else:
        v = verdict({k: costs[k]["label"] for k in costs if k[0] in g["deciding"]})
    second = [k for k in costs if k[0] not in g["deciding"]]
    if second and not bad:
        same = {f"{names[m]}, {b}": costs[(m, b)]["label"] == costs[("qt", b)]["label"] for m, b in second}
        out["gate/second_family_matches"] = len(second) == len(BENCHMARKS) and all(same.values())
        md.append(
            "Second family, same label as Qwen Thinking: "
            + ", ".join(f"{k}: {'yes' if s else 'no'}" for k, s in same.items())
            + "."
        )
    out["gate/verdict"], out["gate/pass"] = v, v in ("benchmark", "model", "either", "both")
    md += ["", f"Rule (pre-registered): {rule}", f"**Verdict: {v}** (gate/pass: {out['gate/pass']})"]

    ex = [
        "# E028: examples picked by rule",
        "",
        (
            "In each box, the first five items in sample order whose answer flips in each direction when the image is hidden. "
            "The last 600 characters of each output are shown."
        ),
        "",
    ]
    for (m, b), views in boxes.items():
        if {"full", "img0"} <= set(views):
            ex += _examples(
                f"{names[m]}, {b}", views, {v: dirs[f"{m}-{b}-{v}"] for v in VIEWS if f"{m}-{b}-{v}" in dirs}
            )
    out["_files"] = {"examples.md": "\n".join(ex) + "\n"}
    return "\n".join(md), out


ANALYZERS = {"G28": analyze_g28}
