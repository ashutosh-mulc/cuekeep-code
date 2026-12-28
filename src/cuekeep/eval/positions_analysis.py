"""The E027 analysis: what renumbering the kept tokens' position ids does to answers and to reasoning traces.

Every number compares a condition with `orig` (FastV with the original ids) on the same items. Both keep the same
tokens, so only the ids differ. `orig-rerun` repeats `orig` and shows how much two identical runs differ, which
is the floor for every trace measure. Nothing passes or fails here (finding study, experiments/E027).

The trace markers are word lists. They count phrases and do not understand them, so they point to where to read,
and traces.md holds paired traces for reading by hand."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..conditions.positions import renumbered
from ..tracking.records import read_jsonl_gz
from .answer_format import plain_text
from .gate_stats import discordant, paired_diff

ARMS = ("full", "orig", "orig-rerun", "seq", "grid", "shift")
PRIMARY = ("seq", "grid")
MODELS = {
    "qt": "Qwen3-VL-4B-Thinking",
    "gt": "GLM-4.1V-9B-Thinking",
    "qi": "Qwen3-VL-4B-Instruct",
    "gb": "GLM-4.1V-9B-Base",
}
THINKING = ("qt", "gt")
DATASETS = ("refcoco", "textvqa", "mathverse")
LOOP_SHARE = 0.5

MARKERS = {
    "absent": r"\b(?:can(?:'t|not) (?:see|make out|read|tell|determine|find|identify)|not (?:visible|clear|shown|"
    r"legible|readable)|unclear|blurry|blurred|hard to (?:see|read|tell)|there(?:'s| is| are) no)\b",
    "recheck": r"\b(?:wait|let me (?:check|look|see|re-?check|re-?read|reconsider|verify)|actually|looking (?:again|"
    r"more carefully|closer)|re-?examin\w*|double[- ]check\w*|hmm+)\b",
    "hedge": r"\b(?:maybe|perhaps|probably|likely|possibly|might|seems?|appears? to|not sure|i think)\b",
    "spatial": r"\b(?:left|right|top|bottom|upper|lower|above|below|cent(?:er|re)|middle|corner)\b",
}
_MARKERS = {k: re.compile(v) for k, v in MARKERS.items()}


def markers(text: str) -> dict[str, int]:
    """How many times each marker list appears in `text`, and its number of words."""
    low = text.lower().replace("\u2019", "'")
    return {"words": len(low.split()), **{k: len(p.findall(low)) for k, p in _MARKERS.items()}}


def divergence(ids: Sequence[int], ref: Sequence[int]) -> int | None:
    """The first step at which two token sequences differ, or None if they are the same."""
    for i, (a, b) in enumerate(zip(ids, ref)):
        if a != b:
            return i
    return None if len(ids) == len(ref) else min(len(ids), len(ref))


def box_shift(kept: Sequence[int], grid: Sequence[int], rect: Sequence[int]) -> list[float] | None:
    """Where the kept tokens of the gold box sit before and after packing, as [dx, dy] in image fractions. This is
    how far a box would move if the model read positions from the ids alone. None if the box keeps no token."""
    h, w = int(grid[0]), int(grid[1])
    keep = np.zeros(h * w, dtype=bool)
    keep[list(kept)] = True
    import torch

    rel = renumbered(torch.from_numpy(keep), h, w, "renum_grid")[0].numpy()
    idx = np.flatnonzero(keep)
    row, col = idx // w, idx % w
    r0, r1, c0, c1 = rect
    inside = (row >= r0) & (row < r1) & (col >= c0) & (col < c1)
    if not inside.any():
        return None
    return [float((rel[2][inside] - col[inside]).mean() / w), float((rel[1][inside] - row[inside]).mean() / h)]


def holm(ps: Sequence[float]) -> list[float]:
    """Holm's step down adjustment of a list of p values."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, top = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = top
    return out


def _by_id(path: Path, field: str) -> dict[str, Any]:
    return {r["id"]: r[field] for r in read_jsonl_gz(path)[0] if field in r}


def condition_items(run_dir: Path, rows: list[dict[str, Any]], thinking: bool) -> dict[str, dict[str, Any]]:
    """The per item measures of one finished condition."""
    from .gate_analysis import repeated_ngram_share  # that module imports this one, so not at the top

    d = Path(run_dir)
    texts, tokens = _by_id(d / "outputs.jsonl.gz", "text"), _by_id(d / "tokens.jsonl.gz", "tokens")
    steps = {r["id"]: r for r in read_jsonl_gz(d / "steps.jsonl.gz")[0]}
    out = {}
    for r in rows:
        text = plain_text(texts.get(r["id"], ""), r.get("answer_format"))
        trace = text.split("</think>")[0] if thinking else text
        st = steps.get(r["id"], {})
        ids = tokens.get(r["id"], [])
        box = r.get("box_rel")
        gt = r.get("gt_box_rel")
        out[r["id"]] = {
            "correct": bool(r["correct"]),
            "score": r.get("score"),
            "iou": r.get("iou"),
            "parsed": r.get("parsed"),
            "answer": r.get("extracted_answer"),
            "gold": r.get("gold"),
            "tokens": int(r["output_tokens"]),
            "hit_cap": bool(r["hit_cap"]),
            "think_closed": r.get("think_closed"),
            "loop": bool(len(ids) >= 16 and repeated_ngram_share(ids) >= LOOP_SHARE),
            "ids": ids,
            "text": text,
            "seen": {l: float(np.mean(v)) for l, v in (st.get("seen_mass") or {}).items() if v},
            "entropy": float(np.mean(st["entropy"])) if st.get("entropy") else None,
            "kept": st.get("kept"),
            "grid": r.get("grid"),
            "rect": r.get("key_rect"),
            "centre": [(box[0] + box[2]) / 2000, (box[1] + box[3]) / 2000] if box else None,
            "gt_centre": [(gt[0] + gt[2]) / 2000, (gt[1] + gt[3]) / 2000] if gt else None,
            **markers(trace),
        }
    return out


# ----------------------------------------------------------------------------- tables


def _pts(d: dict[str, float]) -> str:
    return f"{100 * d['diff']:+.1f} [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"


def _num(d: dict[str, float], digits: int = 2) -> str:
    return f"{d['diff']:+.{digits}f} [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def accuracy(x: dict[str, Any]) -> float:
    """The dataset's own score where it has one (TextVQA gives partial credit), else right or wrong."""
    return float(x["score"]) if x["score"] is not None else float(x["correct"])


def _paired(a: dict[str, Any], b: dict[str, Any], fn) -> dict[str, float]:
    """fn(a) - fn(b) over the items both conditions have."""
    ids = [i for i in a if i in b and fn(a[i]) is not None and fn(b[i]) is not None]
    return paired_diff([fn(a[i]) for i in ids], [fn(b[i]) for i in ids])


def _rate_of(key: str):
    return lambda x: 100.0 * x[key] / max(x["words"], 1)


def _middle_layer(items: dict[str, Any]) -> str | None:
    layers = sorted({l for x in items.values() for l in x["seen"]}, key=int)
    return layers[len(layers) // 2] if layers else None


def outcome_table(group: dict[str, dict[str, Any]], p_adj: dict[str, float]) -> list[str]:
    """Accuracy, length and how the trace moved, one row per condition."""
    base = group.get("orig")
    md = [
        (
            "| condition | n | acc % | acc − orig, pts [95% CI] | Holm p | parsed % | tokens / orig [95% CI] | same "
            "tokens as orig % | first divergence (share of orig length, median) | hit cap % | loops % | image "
            "attention (seen) | seen − orig |"
        ),
        "|" + "---|" * 13,
    ]
    layer = _middle_layer(base or next(iter(group.values())))
    for arm in ARMS:
        it = group.get(arm)
        if not it:
            continue
        acc = 100 * _mean(accuracy(x) for x in it.values())
        delta = ratio = same = div = seen_d = "—"
        if base and arm != "orig":
            delta = _pts(_paired(it, base, accuracy))
            lr = _paired(it, base, lambda x: math.log(max(x["tokens"], 1)))
            ratio = f"{math.exp(lr['diff']):.2f} [{math.exp(lr['lo']):.2f}, {math.exp(lr['hi']):.2f}]"
            if arm != "full":
                ids = [i for i in it if i in base]
                divs = [(divergence(it[i]["ids"], base[i]["ids"]), max(len(base[i]["ids"]), 1)) for i in ids]
                same = f"{100 * _mean(d is None for d, _ in divs):.0f}"
                fr = [d / n for d, n in divs if d is not None]
                div = f"{np.median(fr):.2f}" if fr else "—"
            if layer:
                seen_d = _num(_paired(it, base, lambda x: x["seen"].get(layer)), 3)
        seen = _mean(x["seen"].get(layer) for x in it.values()) if layer else float("nan")
        parsed = [x["parsed"] for x in it.values() if x["parsed"] is not None]
        md.append(
            f"| {arm} | {len(it)} | {acc:.1f} | {delta} | {f'{p_adj[arm]:.3f}' if arm in p_adj else '—'} | "
            f"{100 * _mean(parsed):.0f} | {ratio} | {same} | {div} | {100 * _mean(x['hit_cap'] for x in it.values()):.0f} | "
            f"{100 * _mean(x['loop'] for x in it.values()):.0f} | {seen:.3f} | {seen_d} |"
        )
    ious = [
        f"{arm} {_mean(x['iou'] for x in group[arm].values()):.3f}"
        for arm in ARMS
        if arm in group and any(x["iou"] is not None for x in group[arm].values())
    ]
    if ious:
        md.append("\nMean IoU: " + ", ".join(ious) + ".")
    if layer:
        md.append(
            f"\nImage attention is the share on the image tokens a step can see, at layer {layer}, averaged over "
            "the steps of each trace."
        )
    return md


def content_table(group: dict[str, dict[str, Any]]) -> list[str]:
    """What the traces say, by the word lists, per 100 words of reasoning."""
    base = group.get("orig")
    md = [
        (
            "| condition | words | traces with an 'cannot see' phrase % | change, pts | rechecks / 100 words | change | "
            "hedges / 100 words | change | spatial words / 100 words | change |"
        ),
        "|" + "---|" * 10,
    ]
    for arm in ARMS:
        it = group.get(arm)
        if not it:
            continue
        cells = [arm, f"{_mean(x['words'] for x in it.values()):.0f}"]
        has = lambda x: float(x["absent"] > 0)
        cells.append(f"{100 * _mean(has(x) for x in it.values()):.0f}")
        cells.append(_pts(_paired(it, base, has)) if base and arm != "orig" else "—")
        for key in ("recheck", "hedge", "spatial"):
            cells.append(f"{_mean(_rate_of(key)(x) for x in it.values()):.2f}")
            cells.append(_num(_paired(it, base, _rate_of(key))) if base and arm != "orig" else "—")
        md.append("| " + " | ".join(cells) + " |")
    return md


def box_table(group: dict[str, dict[str, Any]]) -> list[str]:
    """RefCOCO: whether predicted boxes move the way the renumbering moved the tokens. Items where orig is right."""
    base = group.get("orig")
    if not base:
        return []
    md = [
        (
            "| condition | n | mean box shift x, y (image fractions) | expected if ids are read literally (grid only) | "
            "slope x [95% CI] | slope y [95% CI] |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for arm in ("orig-rerun", "seq", "grid", "shift"):
        it = group.get(arm)
        if not it:
            continue
        ids = [i for i in it if i in base and base[i]["correct"] and base[i]["centre"] and it[i]["centre"]]
        obs, exp = [], []
        for i in ids:
            e = (
                box_shift(base[i]["kept"], base[i]["grid"], base[i]["rect"])
                if base[i]["kept"] is not None and base[i]["rect"]
                else None
            )
            if e is not None:
                obs.append([it[i]["centre"][k] - base[i]["centre"][k] for k in (0, 1)])
                exp.append(e)
        if not obs:
            md.append(f"| {arm} | 0 | — | — | — | — |")
            continue
        obs, exp = np.array(obs), np.array(exp)
        cells = [
            arm,
            str(len(obs)),
            f"{obs[:, 0].mean():+.3f}, {obs[:, 1].mean():+.3f}",
            f"{exp[:, 0].mean():+.3f}, {exp[:, 1].mean():+.3f}" if arm == "grid" else "—",
        ]
        for k in (0, 1):
            cells.append(_slope(exp[:, k], obs[:, k]) if arm in ("grid", "orig-rerun") else "—")
        md.append("| " + " | ".join(cells) + " |")
    return md


def _slope(x: np.ndarray, y: np.ndarray, n_boot: int = 4000, seed: int = 0) -> str:
    """Least squares slope of y on x with a bootstrap interval over items."""
    if len(x) < 3 or np.ptp(x) == 0:
        return "—"
    pick = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    bx, by = x[pick], y[pick]
    bx = bx - bx.mean(1, keepdims=True)
    var = (bx * bx).sum(1)
    boots = (bx * by).sum(1)[var > 0] / var[var > 0]
    slope = float(((x - x.mean()) * y).sum() / ((x - x.mean()) ** 2).sum())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return f"{slope:+.2f} [{lo:.2f}, {hi:.2f}]"


def contrasts(groups) -> list[str]:
    """The parts of the effect, H-A, H-B and trace length."""
    acc = accuracy
    md = [
        "### Parts of the effect (accuracy points, paired)",
        "",
        "| model | dataset | shift − orig (text moved) | seq − shift (image ids) | seq − grid |",
        "|---|---|---|---|---|",
    ]
    for (m, ds), g in groups.items():
        cell = lambda a, b: _pts(_paired(g[a], g[b], acc)) if a in g and b in g else "—"
        md.append(f"| {m} | {ds} | {cell('shift', 'orig')} | {cell('seq', 'shift')} | {cell('seq', 'grid')} |")

    md += [
        "",
        "### H-A: the RefCOCO change minus the TextVQA change (points)",
        "",
        "| model | seq | grid |",
        "|---|---|---|",
    ]
    rng = np.random.default_rng(0)
    for m in MODELS:
        cells = []
        for arm in PRIMARY:
            a, b = groups.get((m, "refcoco"), {}), groups.get((m, "textvqa"), {})
            if arm in a and arm in b and "orig" in a and "orig" in b:
                da, db = (
                    np.array([acc(g[arm][i]) - acc(g["orig"][i]) for i in g[arm] if i in g["orig"]]) for g in (a, b)
                )
                boot = da[rng.integers(0, len(da), (10000, len(da)))].mean(1) - db[
                    rng.integers(0, len(db), (10000, len(db)))
                ].mean(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                cells.append(_pts({"diff": da.mean() - db.mean(), "lo": lo, "hi": hi}))
            else:
                cells.append("—")
        md.append(f"| {m} | " + " | ".join(cells) + " |")

    md += [
        "",
        "### H-B: the thinking model's change minus the other model's change, same items (points)",
        "",
        "| pair | dataset | seq | grid |",
        "|---|---|---|---|",
    ]
    for t, o in (("qt", "qi"), ("gt", "gb")):
        for ds in DATASETS[:2]:
            a, b = groups.get((t, ds), {}), groups.get((o, ds), {})
            cells = []
            for arm in PRIMARY:
                if all(arm in g and "orig" in g for g in (a, b)):
                    ids = [i for i in a[arm] if i in a["orig"] and i in b[arm] and i in b["orig"]]
                    d = [(acc(a[arm][i]) - acc(a["orig"][i])) - (acc(b[arm][i]) - acc(b["orig"][i])) for i in ids]
                    cells.append(_pts(paired_diff(d, [0.0] * len(d))))
                else:
                    cells.append("—")
            md.append(f"| {t} − {o} | {ds} | " + " | ".join(cells) + " |")

    md += [
        "",
        "### Trace length and the accuracy change (thinking models, split at the median length under orig)",
        "",
        "| model | dataset | condition | change, short half | change, long half |",
        "|---|---|---|---|---|",
    ]
    for (m, ds), g in groups.items():
        if m not in THINKING or "orig" not in g:
            continue
        mid = float(np.median([x["tokens"] for x in g["orig"].values()]))
        for arm in PRIMARY:
            if arm not in g:
                continue
            cells = []
            for keep in (lambda n: n <= mid, lambda n: n > mid):
                sub = {i: x for i, x in g["orig"].items() if keep(x["tokens"])}
                cells.append(f"{_pts(_paired(g[arm], sub, acc))} (n = {len(sub)})" if sub else "—")
            md.append(f"| {m} | {ds} | {arm} | " + " | ".join(cells) + " |")
    return md


def _clip(text: str, head: int = 2000, tail: int = 800) -> str:
    return (
        text
        if len(text) <= head + tail
        else text[:head] + f"\n[... {len(text) - head - tail} characters ...]\n" + text[-tail:]
    )


def paired_traces(groups, per_kind: int = 3) -> str:
    """For each thinking model and dataset, a few items whose verdict flips or whose trace leaves orig early, with
    both traces, for reading by hand."""
    md = ["# E027 paired traces (orig against renumbered, same items and same kept tokens)"]
    for (m, ds), g in groups.items():
        if m not in THINKING or "orig" not in g:
            continue
        for arm in PRIMARY:
            if arm not in g:
                continue
            kinds: dict[str, list[str]] = {"right -> wrong": [], "wrong -> right": [], "same verdict, early split": []}
            for i in sorted(g[arm]):
                if i not in g["orig"]:
                    continue
                a, b = g["orig"][i], g[arm][i]
                if a["correct"] != b["correct"]:
                    kinds["right -> wrong" if a["correct"] else "wrong -> right"].append(i)
                else:
                    at = divergence(b["ids"], a["ids"])
                    if at is not None and at < 0.25 * len(a["ids"]):
                        kinds["same verdict, early split"].append(i)
            for kind, ids in kinds.items():
                for i in ids[:per_kind]:
                    a, b = g["orig"][i], g[arm][i]
                    md += ["", f"## {MODELS[m]}, {ds}, {arm}, {kind}: {i}", "", f"gold: {a['gold']}"]
                    for name, x in (("orig", a), (arm, b)):
                        md += [
                            "",
                            (
                                f"**{name}**: {'right' if x['correct'] else 'wrong'}, answer {x['answer']}, "
                                f"{x['tokens']} tokens"
                            ),
                            "",
                            "````text",
                            _clip(x["text"]),
                            "````",
                        ]
    return "\n".join(md) + "\n"


def analyze_e027(rows: dict[str, list[dict[str, Any]]], g: dict[str, Any], dirs: dict[str, Path]):
    """The analysis of E027. `rows` and `dirs` are keyed by condition (MathVerse keys carry their arm in front)."""
    groups: dict[tuple, dict[str, Any]] = {}
    for key in sorted(rows):
        m, ds, arm = key.split("/")[-1].split("-", 2)
        groups.setdefault((m, ds), {})[arm] = condition_items(dirs[key], rows[key], m in THINKING)
    order = sorted(groups, key=lambda k: (DATASETS.index(k[1]), list(MODELS).index(k[0])))
    groups = {k: groups[k] for k in order}

    tests = [
        (
            k,
            arm,
            discordant(
                [x[arm][i]["correct"] for i in x[arm] if i in x["orig"]],
                [x["orig"][i]["correct"] for i in x[arm] if i in x["orig"]],
            )["mcnemar_p"],
        )
        for k, x in groups.items()
        for arm in PRIMARY
        if arm in x and "orig" in x
    ]
    adjusted = holm([p for _, _, p in tests])
    p_adj: dict[tuple, dict[str, float]] = {}
    for (k, arm, _), p in zip(tests, adjusted):
        p_adj.setdefault(k, {})[arm] = p

    md = [
        "## E027: position ids after FastV pruning (finding study, no pass rule)",
        "",
        (
            f"Holm adjustment over the {len(tests)} primary tests (seq and grid against orig, exact McNemar on right "
            "or wrong). Accuracy is the dataset's score (TextVQA: official VQA accuracy). The orig-rerun row is the "
            "difference between two identical runs."
        ),
    ]
    for (m, ds), x in groups.items():
        md += ["", f"### {MODELS[m]}, {ds}", ""] + outcome_table(x, p_adj.get((m, ds), {}))
        if m in THINKING:
            md += ["", "Trace content:", ""] + content_table(x)
        if ds == "refcoco":
            box = box_table(x)
            if box:
                md += ["", "Boxes:", ""] + box
    md += [""] + contrasts(groups)

    lines = []
    for (m, ds), x in groups.items():
        for arm, items in x.items():
            for i, v in items.items():
                orig = x.get("orig", {}).get(i)
                lines.append(
                    json.dumps(
                        {
                            "model": m,
                            "dataset": ds,
                            "condition": arm,
                            "id": i,
                            **{k: v[k] for k in v if k not in ("ids", "text", "kept")},
                            "diverges_at": divergence(v["ids"], orig["ids"]) if orig else None,
                        }
                    )
                )
    summary = {
        "gate/verdict": "finding study",
        "gate/pass": None,
        "n_conditions": len(rows),
        "_files": {"traces.md": paired_traces(groups), "per_item.jsonl": "\n".join(lines) + "\n"},
    }
    return "\n".join(md), summary


ANALYZERS = {"E027": analyze_e027}
