"""Counterfactual chart pairs (gate G12; the edited mark's box in each image is G13's key region).

A pair is two renderings of one data table that differ in a single value, chosen so the gold answer
flips. Both images come from the same plotting code with the same figure size, dpi and *fixed* axis
limits, so every pixel outside the edited bar and its value label is identical. `build_pairs` checks this
for every pair: the pixels that differ must lie inside the recorded box (`edit_bbox`, the union of
the edited mark in both images). `mark_bbox[role]` is the edited mark (bar + value label) in one image.

Question kinds (cycled, so they are balanced):
  argmax   "Which <noun> has the highest <measure>?"  edit: raise another bar 20–35 % above the old maximum
  argmin   "Which <noun> has the lowest <measure>?"   edit: lower another bar to 45–65 % of the old minimum
  compare  "Is the <measure> of A higher than that of B?"  edit: move A to the other side of B (gap ≥ 15 % of the
           maximum before; the new value 25–40 % beyond B);
           half the originals answer Yes and half No
Margins: the original answer must be clear too (top-1 ≥ 1.12 × top-2 for argmax, and so on). Values are
rounded to what the value label prints, so the label states the plotted value.

Sources:
  synthetic       tables generated from word lists with a seed (default; no external data).
  chartqa_tables  the underlying CSV tables of ChartQA (Masry et al., Findings of ACL 2022), re-plotted with
                  the same code. ChartQA is GPL-3.0; its use is being cleared by the human
                  (decisions/0008). The CSV layout is not documented on the release pages (checked
                  2026-11-26): this reader assumes a header row, category labels in the first column and
                  numbers in the next one. Check it on a few real files before relying on it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NOUNS: Dict[str, List[str]] = {
    "country": ["Norway", "Chile", "Kenya", "Japan", "Peru", "Spain", "Egypt", "Canada", "Poland", "Vietnam",
                "Ghana", "Brazil", "Sweden", "India", "Mexico", "Turkey"],
    "city": ["Lyon", "Osaka", "Perth", "Quito", "Dakar", "Tampa", "Graz", "Leeds", "Turin", "Kobe", "Bergen",
             "Recife", "Hanoi", "Accra"],
    "company": ["Alder", "Birch", "Cedar", "Maple", "Willow", "Rowan", "Hazel", "Aspen", "Linden", "Spruce",
                "Juniper", "Poplar"],
    "product": ["Kettles", "Lamps", "Bicycles", "Tents", "Helmets", "Scooters", "Blenders", "Heaters",
                "Speakers", "Backpacks", "Monitors", "Drones"],
}
MEASURES: List[Tuple[str, str, str]] = [            # (axis title, unit, phrase used in questions)
    ("Exports", "billion USD", "exports"),
    ("Revenue", "million USD", "revenue"),
    ("Average rainfall", "mm", "average rainfall"),
    ("Visitors", "thousands", "number of visitors"),
    ("Market share", "%", "market share"),
    ("Production", "kt", "production"),
    ("Energy use", "TWh", "energy use"),
]
KINDS = ("argmax", "argmin", "compare")
BAR_COLOR = "#4C72B0"


@dataclass
class Table:
    table_id: str
    noun: str
    measure: str
    unit: str
    phrase: str
    labels: List[str]
    values: List[float]
    source: str


def _decimals(values: Sequence[float]) -> int:
    return 1 if max(values) < 100 else 0


def _round(v: float, decimals: int) -> float:
    return round(v, decimals) if decimals else float(round(v))


def _labels_ok(labels: Sequence[str]) -> bool:
    low = [l.lower() for l in labels]
    return len(set(low)) == len(low) and not any(a != b and a in b for a in low for b in low)


def synthetic_tables(n: int, seed: int) -> List[Table]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        noun = rng.choice(sorted(NOUNS))
        labels = rng.sample(NOUNS[noun], rng.randint(5, 8))
        measure, unit, phrase = rng.choice(MEASURES)
        scale = rng.choice([1.0, 10.0]) if unit != "%" else 1.0
        values = [rng.uniform(10, 90) * scale for _ in labels]
        d = _decimals([v * 1.4 for v in values])                   # room for the edit (≤ 1.35 × max)
        out.append(Table(f"syn{seed}-{i:04d}", noun, measure, unit, phrase, labels,
                         [_round(v, d) for v in values], "synthetic"))
    return out


def _num(s: str) -> Optional[float]:
    s = s.strip().replace(",", "").replace("%", "").replace("$", "").replace("*", "")
    try:
        return float(s)
    except ValueError:
        return None


def read_chartqa_tables(tables_dir: str, n: int, seed: int) -> List[Table]:
    """Up to n single-series tables (4–10 rows, positive values) from a directory of ChartQA CSVs,
    walked in a seeded order of the sorted file names."""
    files = sorted(Path(tables_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no .csv tables in {tables_dir}")
    random.Random(seed).shuffle(files)
    out = []
    for f in files:
        if len(out) >= n:
            break
        with open(f, newline="", encoding="utf-8", errors="replace") as fh:
            rows = [r for r in csv.reader(fh) if r]
        if len(rows) < 5 or len(rows[0]) < 2:
            continue
        header, body = rows[0], rows[1:]
        labels = [r[0].strip() for r in body]
        vals = [_num(r[1]) if len(r) > 1 else None for r in body]
        if not (4 <= len(body) <= 10) or any(v is None or v <= 0 for v in vals):
            continue
        if not _labels_ok(labels) or any(len(l) > 18 or not l for l in labels):
            continue
        d = _decimals([v * 1.4 for v in vals])
        out.append(Table(f"cqa-{f.stem}", header[0].strip() or "category", header[1].strip() or "Value", "",
                         (header[1].strip() or "value").lower(), labels, [_round(v, d) for v in vals],
                         "chartqa_tables"))
    return out


def plan_edit(values: Sequence[float], kind: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    """Which value to change, to what, and the gold answers before and after (indices or Yes/No)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    d = _decimals([v * 1.4 for v in values])
    if kind == "argmax":
        top, second = order[-1], order[-2]
        if values[top] < 1.12 * values[second]:
            return None
        j = rng.choice([i for i in range(n) if i != top])
        new = _round(values[top] * rng.uniform(1.2, 1.35), d)
        return {"index": j, "new": new, "gold_orig": top, "gold_edit": j}
    if kind == "argmin":
        bot, second = order[0], order[1]
        if values[second] < 1.12 * values[bot]:
            return None
        j = rng.choice([i for i in range(n) if i != bot])
        new = _round(values[bot] * rng.uniform(0.45, 0.65), d)
        if new <= 0:
            return None
        return {"index": j, "new": new, "gold_orig": bot, "gold_edit": j}
    if kind == "compare":
        hi = max(values)
        cands = [(a, b) for a in range(n) for b in range(n) if a != b and abs(values[a] - values[b]) >= 0.15 * hi]
        want_yes = rng.random() < 0.5                    # balance the original answers
        cands = [(a, b) for a, b in cands if (values[a] > values[b]) == want_yes] or cands
        if not cands:
            return None
        a, b = rng.choice(cands)
        if values[a] > values[b]:
            new, g0, g1 = _round(values[b] * rng.uniform(0.6, 0.75), d), "Yes", "No"
        else:
            new, g0, g1 = _round(values[b] * rng.uniform(1.25, 1.4), d), "No", "Yes"
        return {"index": a, "other": b, "new": new, "gold_orig": g0, "gold_edit": g1}
    raise ValueError(f"unknown kind {kind!r}")


def check_edit(values: Sequence[float], edited: Sequence[float], plan: Dict[str, Any], kind: str) -> bool:
    """The gold answers follow from the values, with clear margins, before and after."""
    def clear_arg(vs, best, sign):
        others = [v for i, v in enumerate(vs) if i != best]
        return (vs[best] >= 1.1 * max(others)) if sign > 0 else (min(others) >= 1.1 * vs[best])
    if kind == "argmax":
        return clear_arg(values, plan["gold_orig"], 1) and clear_arg(edited, plan["gold_edit"], 1)
    if kind == "argmin":
        return clear_arg(values, plan["gold_orig"], -1) and clear_arg(edited, plan["gold_edit"], -1)
    a, b = plan["index"], plan["other"]
    before = "Yes" if values[a] > values[b] else "No"
    after = "Yes" if edited[a] > edited[b] else "No"
    gap = abs(edited[a] - edited[b]) >= 0.15 * max(edited)
    return before == plan["gold_orig"] and after == plan["gold_edit"] and before != after and gap


def question_for(table: Table, kind: str, plan: Dict[str, Any]) -> str:
    if kind == "argmax":
        return f"Which {table.noun} has the highest {table.phrase}? Answer with the {table.noun} name only."
    if kind == "argmin":
        return f"Which {table.noun} has the lowest {table.phrase}? Answer with the {table.noun} name only."
    a, b = table.labels[plan["index"]], table.labels[plan["other"]]
    return f"Is the {table.phrase} of {a} higher than that of {b}? Answer Yes or No."


def render_bar_chart(labels: Sequence[str], values: Sequence[float], *, orient: str, title: str, axis_label: str,
                     vmax: float, decimals: int, path: Path, size: Tuple[int, int] = (800, 600),
                     dpi: int = 100) -> List[Tuple[float, float, float, float]]:
    """Draw a bar chart; return each bar's box (bar ∪ value label) in pixels, [x0, y0, x1, y1], top-left origin.

    Uses the object API (no pyplot state) and matplotlib's default style, so the output depends only on
    the arguments and the matplotlib/FreeType versions (recorded in the manifest).
    """
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

    W, H = size
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        fig = Figure(figsize=(W / dpi, H / dpi), dpi=dpi)
        canvas = FigureCanvasAgg(fig)
        x = list(range(len(labels)))
        fmt = f"{{:.{decimals}f}}"
        if orient == "v":
            ax = fig.add_axes((0.10, 0.12, 0.86, 0.78))
            bars = ax.bar(x, values, width=0.6, color=BAR_COLOR)
            ax.set_xticks(x, labels, fontsize=11)
            ax.set_ylim(0, vmax)
            ax.set_ylabel(axis_label, fontsize=11)
            texts = [ax.text(i, v + 0.01 * vmax, fmt.format(v), ha="center", va="bottom", fontsize=10)
                     for i, v in zip(x, values)]
        elif orient == "h":
            ax = fig.add_axes((0.17, 0.10, 0.78, 0.80))
            bars = ax.barh(x, values, height=0.6, color=BAR_COLOR)
            ax.set_yticks(x, labels, fontsize=11)
            ax.invert_yaxis()
            ax.set_xlim(0, vmax)
            ax.set_xlabel(axis_label, fontsize=11)
            texts = [ax.text(v + 0.01 * vmax, i, fmt.format(v), ha="left", va="center", fontsize=10)
                     for i, v in zip(x, values)]
        else:
            raise ValueError("orient must be v or h")
        ax.set_title(title, fontsize=13)
        ax.spines[["top", "right"]].set_visible(False)
        canvas.draw()
        renderer = canvas.get_renderer()
        boxes = []
        for bar, t in zip(bars, texts):
            bb = Bbox.union([bar.get_window_extent(renderer), t.get_window_extent(renderer)])
            boxes.append((max(0.0, bb.x0 - 1), max(0.0, H - bb.y1 - 1), min(float(W), bb.x1 + 1), min(float(H), H - bb.y0 + 1)))
        fig.savefig(path, dpi=dpi, metadata={"Software": None})
    return boxes


def _pixels(path: Path):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def pixel_sha256(path: Path) -> str:
    return hashlib.sha256(_pixels(path).tobytes()).hexdigest()


def diff_box(a: Path, b: Path) -> Optional[Tuple[int, int, int, int]]:
    """[x0, y0, x1, y1) of the pixels that differ between two same-size images (None if identical)."""
    import numpy as np
    pa, pb = _pixels(a), _pixels(b)
    if pa.shape != pb.shape:
        raise ValueError(f"{a.name} and {b.name} differ in size: {pa.shape} vs {pb.shape}")
    ys, xs = np.nonzero((pa != pb).any(-1))
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def build_pairs(tables: Sequence[Table], out_dir: str, n_pairs: int, seed: int,
                size: Tuple[int, int] = (800, 600), dpi: int = 100) -> Dict[str, Any]:
    """Render up to n_pairs pairs into out_dir (images/, pairs.jsonl, manifest.json); verify each one."""
    import matplotlib

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pairs, skipped = [], 0
    for t in tables:
        if len(pairs) >= n_pairs:
            break
        k = len(pairs)
        kind = KINDS[k % len(KINDS)]
        orient = "v" if (k // len(KINDS)) % 2 == 0 else "h"
        if not _labels_ok(t.labels):
            skipped += 1
            continue
        plan = plan_edit(t.values, kind, rng)
        if plan is None:
            skipped += 1
            continue
        edited = list(t.values)
        edited[plan["index"]] = plan["new"]
        if not check_edit(t.values, edited, plan, kind):
            skipped += 1
            continue
        decimals = _decimals([v * 1.4 for v in t.values])
        vmax = 1.18 * max(max(t.values), max(edited))
        title = f"{t.measure} ({t.unit}) by {t.noun}" if t.unit else f"{t.measure} by {t.noun}"
        axis = f"{t.measure} ({t.unit})" if t.unit else t.measure
        pid = f"p{k:03d}-{t.table_id}-{kind}"
        paths = {r: out / "images" / f"{pid}-{r}.png" for r in ("orig", "edit")}
        boxes_o = render_bar_chart(t.labels, t.values, orient=orient, title=title, axis_label=axis, vmax=vmax,
                                   decimals=decimals, path=paths["orig"], size=size, dpi=dpi)
        boxes_e = render_bar_chart(t.labels, edited, orient=orient, title=title, axis_label=axis, vmax=vmax,
                                   decimals=decimals, path=paths["edit"], size=size, dpi=dpi)
        i = plan["index"]
        bo, be = boxes_o[i], boxes_e[i]
        box = [min(bo[0], be[0]), min(bo[1], be[1]), max(bo[2], be[2]), max(bo[3], be[3])]
        dbox = diff_box(paths["orig"], paths["edit"])
        if dbox is None or not (dbox[0] >= box[0] - 1 and dbox[1] >= box[1] - 1 and dbox[2] <= box[2] + 1
                                and dbox[3] <= box[3] + 1):
            raise RuntimeError(f"{pid}: pixels outside the edited mark changed (diff {dbox}, mark {box})")
        def gold(g):
            return t.labels[g] if isinstance(g, int) else g
        pairs.append({
            "pair_id": pid, "kind": kind, "orient": orient, "source": t.source, "table_id": t.table_id,
            "noun": t.noun, "measure": t.measure, "unit": t.unit, "labels": t.labels,
            "values_orig": t.values, "values_edit": edited, "edit_index": i, "edit_label": t.labels[i],
            "other_index": plan.get("other"), "question": question_for(t, kind, plan),
            "gold_orig": gold(plan["gold_orig"]), "gold_edit": gold(plan["gold_edit"]),
            "edit_bbox": [round(v, 1) for v in box], "diff_bbox": list(dbox), "img_size": list(size),
            "mark_bbox": {"orig": [round(v, 1) for v in bo], "edit": [round(v, 1) for v in be]},
            "images": {r: str(p.relative_to(out)) for r, p in paths.items()},
            "pixel_sha256": {r: pixel_sha256(p) for r, p in paths.items()},
        })
    if len(pairs) < n_pairs:
        raise RuntimeError(f"only {len(pairs)} of {n_pairs} pairs could be built ({skipped} tables skipped)")
    with open(out / "pairs.jsonl", "w") as fh:
        for p in pairs:
            fh.write(json.dumps(p) + "\n")
    digest = hashlib.sha256("".join(p["pixel_sha256"]["orig"] + p["pixel_sha256"]["edit"] for p in pairs).encode()).hexdigest()
    manifest = {
        "n_pairs": len(pairs), "seed": seed, "size": list(size), "dpi": dpi, "skipped_tables": skipped,
        "sources": sorted({p["source"] for p in pairs}), "kinds": {k: sum(p["kind"] == k for p in pairs) for k in KINDS},
        "matplotlib": matplotlib.__version__, "freetype": matplotlib.ft2font.__freetype_version__,
        "pixels_sha256": digest,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_pairs(pairs_dir: str) -> List[Dict[str, Any]]:
    path = Path(pairs_dir) / "pairs.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; build it with scripts/make_pairs.py")
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def pair_items(pairs: Sequence[Dict[str, Any]], pairs_dir: str, roles: Sequence[str] = ("orig", "edit")) -> List[Dict[str, Any]]:
    """One item per (pair, role), in pair order: what the condition runner consumes."""
    from PIL import Image

    items = []
    for p in pairs:
        for role in roles:
            img = Image.open(Path(pairs_dir) / p["images"][role]).convert("RGB")
            gold = p[f"gold_{role}"]
            items.append({
                "id": f"{p['pair_id']}-{role}", "image": img, "question": p["question"], "system": None,
                "answer": gold, "bbox": None,
                "meta": {"kind": p["kind"], "labels": p["labels"]},
                "region": {"bbox": p["mark_bbox"][role], "img_size": p["img_size"]},
                "row_extra": {"dataset": "chart_pairs", "pair_id": p["pair_id"], "role": role, "pair_kind": p["kind"],
                              "orient": p["orient"], "source": p["source"]},
            })
    return items


_YESNO = re.compile(r"(?<![A-Za-z])(yes|no)(?![A-Za-z])", re.IGNORECASE)


def score_chart(text: str, gold: str, kind: str, labels: Sequence[str]) -> Dict[str, Any]:
    """Answer after </think> (the \\boxed{} content if any). A missing </think> (trace cut by the cap) is
    no answer. Labels: the distinct labels mentioned; one → that label; several → the first, flagged."""
    from ..eval.scoring import last_boxed

    if "</think>" not in text:
        return {"pred": None, "correct": False, "parsed": False, "ambiguous": False}
    final = text.split("</think>")[-1]
    region = last_boxed(final) or final
    if kind == "compare":
        hits = [(m.start(), m.group(1).capitalize()) for m in _YESNO.finditer(region)]
    else:
        hits = []
        for lab in labels:
            m = re.search(r"(?<![A-Za-z])" + re.escape(lab) + r"(?![A-Za-z])", region, re.IGNORECASE)
            if m:
                hits.append((m.start(), lab))
    hits.sort()
    distinct = list(dict.fromkeys(h[1] for h in hits))
    pred = distinct[0] if distinct else None
    return {"pred": pred, "correct": pred is not None and pred.lower() == str(gold).lower(),
            "parsed": pred is not None, "ambiguous": len(distinct) > 1}


def table_to_dict(t: Table) -> Dict[str, Any]:
    return asdict(t)
