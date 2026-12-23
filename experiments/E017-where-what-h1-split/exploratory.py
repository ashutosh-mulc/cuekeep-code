"""E017, exploratory follow-ups (decided 2026-12-22, after the results, NOT pre-registered, they decide nothing).

Why: G18 passed on its pre-registered rule, but the map of kept tokens, which the pre-registration listed as a
reported diagnostic with a prediction ("FastV keeps the interior and drops the border"), came out the other way
round: FastV keeps less of the box interior than random does. These follow-ups ask what the RefCOCO loss is made
of, and whether it goes with the tokens FastV dropped:

  A. What the failures on RefCOCO look like: for each wrong box, its IoU with the gold box (0 = no overlap, a
     wrong object or a box elsewhere, 0.25 to 0.5 = the right region drawn too loosely or too tightly). Also for
     the items the full model gets right and the pruned model gets wrong.
  B. Coverage by kept tokens and correctness: the share of the gold box's cells that the condition kept, on items
     it gets right and wrong, within thirds of box size (small boxes fail more often and could drive the gap),
     and an AUROC on the items the full model gets right (does more coverage go with keeping the item?), with a
     bootstrap 95 % interval.
  C. Trace length under pruning: the ratio of output tokens to the full run's for each item, and cap hits.
  D. Reproducibility on short traces: E016's `./ck smoke` rerun of 3 items in 6 full conditions against the
     main runs (same code, inputs and greedy decoding). Skipped when runs/E016-where-what-floor/_smoke is absent.
  E. FastV against random selection on both tasks, paired per item (the gate reports this contrast on RefCOCO
     only): items better and worse, an exact sign test and a bootstrap 95 % interval, as in the gate analysis.

Added later on 2026-12-22, in the full audit of E016 and E017 (same status: exploratory, decides nothing):

  F. Losses on RefCOCO that are shared or specific to one selection: items lost under both selections against the
     overlap that independence would give (hypergeometric tail), with box size and FastV's coverage per group.
  G. Task by selection: (RefCOCO change minus TextVQA change) for each selection and the difference between
     them. Items are resampled within each dataset, jointly for both selections (they share items).
  H. RefCOCO at other IoU thresholds (0.3, 0.7) and mean IoU, against Full and FastV against random, and box
     size relative to the gold box.
  I. Agreement with Full: the same normalised TextVQA answer, and a RefCOCO box overlapping Full's (IoU at least
     0.5).
  J. Traces in which the model says the named object is not in the image (a fixed phrase list, read by hand).
  K. Wall time: tokens, seconds and capped traces per condition against Full, for planning G19 to G21.

Usage (from the repo root): python experiments/E017-where-what-h1-split/exploratory.py
Reads the curated rows in experiments/E016-where-what-floor/results and
experiments/E017-where-what-h1-split/results, and writes
experiments/E017-where-what-h1-split/results/exploratory.md."""
from __future__ import annotations

import gzip
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cuekeep.eval.wherewhat_scoring import vqa_normalize  # noqa: E402

E16 = REPO / "experiments/E016-where-what-floor/results"
E17 = REPO / "experiments/E017-where-what-h1-split/results"
SMOKE = E16 / "_smoke"  # E016's `./ck smoke` rerun, curated. Before that it was runs/E016-where-what-floor/_smoke/...
if not SMOKE.exists():
    SMOKE = REPO / "runs/E016-where-what-floor/_smoke/runs/E016-where-what-floor"
OUT = E17 / "exploratory.md"
ABSENT = re.compile(r"(does not exist|doesn't exist|not (?:present|visible|in the image|found)|can(?:no|')t (?:find|see|locate)"
                    r"|there(?: is|'s) no |no such |isn't (?:any|a) |is not in the image|no [a-z]+ (?:in|visible in) the image)",
                    re.IGNORECASE)


def load(d: Path) -> dict[str, dict]:
    rows = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()]
    return {r["id"]: r for r in rows}


def area(r: dict) -> float:
    b = r["gt_box_rel"]
    return (b[2] - b[0]) * (b[3] - b[1]) / 1e6


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(a random kept item has more coverage than a random lost item). Ties count half."""
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def auroc_ci(pos: list[float], neg: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = sorted(auroc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def paired(a: dict[str, dict], b: dict[str, dict], n: int = 10000, seed: int = 0) -> str:
    return paired_values({i: r["score"] for i, r in a.items()}, {i: r["score"] for i, r in b.items()}, n, seed)


def paired_values(a: dict[str, float], b: dict[str, float], n: int = 10000, seed: int = 0) -> str:
    """The paired difference a minus b in points, with its bootstrap interval, win counts and sign test."""
    ids = sorted(a)
    d = [100 * (a[i] - b[i]) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    k, m = min(pos, neg), pos + neg
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return (f"{st.mean(d):+.1f} [{means[int(0.025 * n)]:+.1f}, {means[int(0.975 * n) - 1]:+.1f}] | {pos} / {neg} | {p:.2g}")


def texts(d: Path) -> dict[str, str]:
    with gzip.open(d / "outputs.jsonl.gz", "rt") as f:
        return {o["id"]: o["text"] for o in (json.loads(l) for l in f if l.strip())}


def boot_ci(d: list[float], n: int = 10000, seed: int = 0) -> str:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return f"{st.mean(d):+.3f} [{means[int(0.025 * n)]:+.3f}, {means[int(0.975 * n) - 1]:+.3f}]"


def box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def hits_at(r: dict, thr: float) -> float:
    return float(bool(r.get("parsed")) and r["iou"] >= thr)


def anatomy(rows: list[dict]) -> str:
    unparsed = sum(not r.get("parsed", True) for r in rows)
    ious = [r["iou"] for r in rows if r.get("parsed", True) and r.get("iou") is not None]
    return (f"{len(rows)} | {unparsed} | {sum(i == 0 for i in ious)} | {sum(0 < i < 0.25 for i in ious)} | "
            f"{sum(0.25 <= i < 0.5 for i in ious)}")


def main() -> str:
    """Build the exploratory report of E017."""
    full = {ds: load(E16 / f"t-{ds}-full") for ds in ("refcoco", "textvqa")}
    cond = {f"{ds}-{m}": load(E17 / f"t-{ds}-{m}") for ds in ("refcoco", "textvqa") for m in ("fastv", "random")}
    fr = full["refcoco"]
    md = ["# E017 exploratory follow-ups (not pre-registered; decide nothing)", "",
          "n = 100 RefCOCO and 100 TextVQA items; Full is E016's run on the same items. Both pruned conditions keep",
          "25 % of the image tokens from layer 2 (measured visible share 0.249 to 0.250 on every item).", ""]

    md += ["## A. Failure anatomy on RefCOCO (IoU of the wrong box with the gold box)", "",
           "| condition, items | n | unparsed | IoU = 0 | 0 < IoU < 0.25 | 0.25 <= IoU < 0.5 |", "|---|---|---|---|---|---|"]
    md.append(f"| full, all wrong | {anatomy([r for r in fr.values() if r['score'] < 1])} |")
    for m in ("fastv", "random"):
        c = cond[f"refcoco-{m}"]
        md.append(f"| {m}, all wrong | {anatomy([r for r in c.values() if r['score'] < 1])} |")
        md.append(f"| {m}, full right and {m} wrong | {anatomy([c[i] for i in fr if fr[i]['score'] == 1 and c[i]['score'] < 1])} |")

    md += ["", "## B. Kept share of the gold box and correctness (RefCOCO)", "",
           "Mean share of the gold box's cells kept, on items the condition gets right / wrong. Interior = cells wholly",
           "inside the box. Box thirds are by the box's share of the image (same cut points for both conditions).", "",
           "| condition | interior, right / wrong | whole box, right / wrong | small boxes | middle | large |",
           "|---|---|---|---|---|---|"]
    by_size = sorted(fr, key=lambda i: area(fr[i]))
    thirds = [by_size[k * len(by_size) // 3:(k + 1) * len(by_size) // 3] for k in range(3)]
    auc_lines = []
    for m in ("fastv", "random"):
        c = cond[f"refcoco-{m}"]
        right = [r for r in c.values() if r["score"] == 1]
        wrong = [r for r in c.values() if r["score"] < 1]
        cells = []
        for part in thirds:
            pr = [c[i]["cover_box"] for i in part if c[i]["score"] == 1]
            pw = [c[i]["cover_box"] for i in part if c[i]["score"] < 1]
            cells.append(f"{st.mean(pr):.2f} (n={len(pr)}) / {st.mean(pw):.2f} (n={len(pw)})" if pr and pw else "n/a")
        md.append(f"| {m} | {st.mean(r['cover_interior'] for r in right):.3f} / {st.mean(r['cover_interior'] for r in wrong):.3f} | "
                  f"{st.mean(r['cover_box'] for r in right):.3f} / {st.mean(r['cover_box'] for r in wrong):.3f} | "
                  + " | ".join(cells) + " |")
        kept = [c[i]["cover_box"] for i in fr if fr[i]["score"] == 1 and c[i]["score"] == 1]
        lost = [c[i]["cover_box"] for i in fr if fr[i]["score"] == 1 and c[i]["score"] < 1]
        lo, hi = auroc_ci(kept, lost)
        auc_lines.append(f"- {m}: AUROC {auroc(kept, lost):.2f} [{lo:.2f}, {hi:.2f}] on the {len(kept) + len(lost)} items "
                         f"Full gets right ({len(lost)} lost; mean whole-box share kept {st.mean(kept):.3f} vs lost {st.mean(lost):.3f}).")
    md += ["", "Does more coverage of the gold box go with keeping an item the full model solves?", ""] + auc_lines

    md += ["", "## C. Trace length under pruning (paired with Full)", "",
           "| condition | median length ratio | items at least 2x longer | cap hits (Full) | lost items that hit the cap |",
           "|---|---|---|---|---|"]
    for k, c in cond.items():
        f = full[k.split("-")[0]]
        ratios = [c[i]["output_tokens"] / max(1, f[i]["output_tokens"]) for i in f]
        lost = [i for i in f if f[i]["score"] > c[i]["score"]]
        md.append(f"| {k} | {st.median(ratios):.2f} | {sum(x >= 2 for x in ratios)} | {sum(c[i]['hit_cap'] for i in c)} "
                  f"({sum(f[i]['hit_cap'] for i in f)}) | {sum(c[i]['hit_cap'] for i in lost)} of {len(lost)} |")

    md += ["", "## D. Reproducibility on short traces (E016's smoke rerun)", ""]
    if SMOKE.exists():
        md += ["| condition | items | same answer | same length |", "|---|---|---|---|"]
        tot = same = 0
        for d in sorted(SMOKE.iterdir()):
            if not (d / "results.jsonl").exists():
                continue
            sm, mn = load(d), load(E16 / d.name)
            n = sum(i in mn for i in sm)
            sa = sum(sm[i]["extracted_answer"] == mn[i]["extracted_answer"] for i in sm if i in mn)
            sl = sum(sm[i]["output_tokens"] == mn[i]["output_tokens"] for i in sm if i in mn)
            tot, same = tot + n, same + sa
            md.append(f"| {d.name} | {n} | {sa} | {sl} |")
        md += ["", f"{same} of {tot} answers reproduce. A handful of items cannot set a floor. They only say that the",
               "13 % rerun floor measured on MathVerse's long traces need not carry over to traces of a few hundred tokens."]
    else:
        md.append(f"Skipped: {SMOKE.relative_to(REPO)} is not here.")
    md += ["", "## E. FastV against random selection, paired per item", "",
           "| task | FastV - random, pts [95% CI] | items FastV better / worse | p (exact sign) |", "|---|---|---|---|"]
    for ds in ("refcoco", "textvqa"):
        md.append(f"| {ds} | {paired(cond[f'{ds}-fastv'], cond[f'{ds}-random'])} |")
    md += later_sections(full, cond)
    return "\n".join(md) + "\n"


def later_sections(full: dict[str, dict], cond: dict[str, dict]) -> list[str]:
    """Sections F to K (added in the full audit, 2026-12-22)."""
    fr, ids = full["refcoco"], sorted(full["refcoco"])
    fv, rd = cond["refcoco-fastv"], cond["refcoco-random"]
    md = ["", "## F. Shared and selection-specific losses on RefCOCO", ""]
    right = [i for i in ids if fr[i]["score"] == 1]
    lost = {m: {i for i in right if cond[f"refcoco-{m}"][i]["score"] < 1} for m in ("fastv", "random")}
    both = lost["fastv"] & lost["random"]
    n, k, m_ = len(right), len(lost["fastv"]), len(lost["random"])
    tail = sum(math.comb(k, x) * math.comb(n - k, m_ - x) for x in range(len(both), min(k, m_) + 1)) / math.comb(n, m_)
    md += [f"Of the {n} items Full gets right, FastV loses {k} and random loses {m_}; {len(both)} are lost under both, where",
           f"independent losses would share {k * m_ / n:.1f} (P(overlap ≥ {len(both)}) = {tail:.2g}, hypergeometric).", "",
           "| group | items | median gold box, share of image | FastV: share of the box kept | random: share kept |",
           "|---|---|---|---|---|"]
    groups = {"lost under both": both, "FastV only": lost["fastv"] - both, "random only": lost["random"] - both,
              "kept under both": set(right) - lost["fastv"] - lost["random"]}
    for g, s in groups.items():
        if s:
            md.append(f"| {g} | {len(s)} | {st.median(area(fr[i]) for i in s):.3f} | "
                      f"{st.mean(fv[i]['cover_box'] for i in s):.3f} | {st.mean(rd[i]['cover_box'] for i in s):.3f} |")

    md += ["", "## G. Task by selection (change on RefCOCO − change on TextVQA, points)", ""]
    d = {(ds, m): [100 * (cond[f"{ds}-{m}"][i]["score"] - full[ds][i]["score"]) for i in sorted(full[ds])]
         for ds in ("refcoco", "textvqa") for m in ("fastv", "random")}
    rng, B = random.Random(0), 10000
    draws = {"fastv": [], "random": [], "fastv − random": []}
    for _ in range(B):
        s = {}
        for ds in ("refcoco", "textvqa"):
            idx = [rng.randrange(len(d[(ds, "fastv")])) for _ in d[(ds, "fastv")]]
            for m in ("fastv", "random"):
                s[(ds, m)] = sum(d[(ds, m)][j] for j in idx) / len(idx)
        f_, r_ = s[("refcoco", "fastv")] - s[("textvqa", "fastv")], s[("refcoco", "random")] - s[("textvqa", "random")]
        draws["fastv"].append(f_)
        draws["random"].append(r_)
        draws["fastv − random"].append(f_ - r_)
    point = {m: st.mean(d[("refcoco", m)]) - st.mean(d[("textvqa", m)]) for m in ("fastv", "random")}
    point["fastv − random"] = point["fastv"] - point["random"]
    md += ["| selection | RefCOCO change − TextVQA change [95% CI] |", "|---|---|"]
    for key, v in draws.items():
        v.sort()
        md.append(f"| {key} | {point[key]:+.1f} [{v[int(0.025 * B)]:+.1f}, {v[int(0.975 * B) - 1]:+.1f}] |")
    md += ["", "Random selection costs both tasks about the same. The where/what asymmetry belongs to FastV's selection."]

    md += ["", "## H. RefCOCO at other IoU thresholds, and box geometry", "",
           "| measure | Full | FastV | random | FastV − Full [95% CI] | random − Full | FastV − random |",
           "|---|---|---|---|---|---|---|"]
    for thr in (0.3, 0.5, 0.7):
        a = {c: {i: hits_at(rows[i], thr) for i in ids} for c, rows in (("full", fr), ("fastv", fv), ("random", rd))}
        md.append(f"| Acc@IoU≥{thr} | {100 * st.mean(a['full'].values()):.0f} | {100 * st.mean(a['fastv'].values()):.0f} | "
                  f"{100 * st.mean(a['random'].values()):.0f} | "
                  + " | ".join(paired_values(a[x], a[y]).split(" | ")[0] for x, y in
                               (("fastv", "full"), ("random", "full"), ("fastv", "random"))) + " |")
    iou = {c: {i: (rows[i]["iou"] if rows[i]["parsed"] else 0.0) for i in ids} for c, rows in
           (("full", fr), ("fastv", fv), ("random", rd))}
    md.append(f"| mean IoU | {st.mean(iou['full'].values()):.3f} | {st.mean(iou['fastv'].values()):.3f} | "
              f"{st.mean(iou['random'].values()):.3f} | "
              + " | ".join(boot_ci([iou[x][i] - iou[y][i] for i in ids]) for x, y in
                           (("fastv", "full"), ("random", "full"), ("fastv", "random"))) + " |")
    md += ["", "| condition | parsed | median IoU | lower quartile IoU | median box area / gold area |", "|---|---|---|---|---|"]
    for c, rows in (("full", fr), ("fastv", fv), ("random", rd)):
        ok = [r for r in rows.values() if r["parsed"]]
        ious = sorted(r["iou"] for r in ok)
        ratio = [((r["box_rel"][2] - r["box_rel"][0]) * (r["box_rel"][3] - r["box_rel"][1])) / (area(r) * 1e6) for r in ok]
        md.append(f"| {c} | {len(ok)} | {st.median(ious):.2f} | {ious[len(ious) // 4]:.2f} | {st.median(ratio):.2f} |")
    md += ["", "Both selections blur the boxes the model draws, also on items still scored correct. On all 100 items FastV",
           "cannot be told apart from random on locating at any threshold. (On the 88 items Full solves, the README's",
           "item-level filter puts FastV − random at −11.4 [−21.6, −1.1] at IoU 0.5, a lead rather than a finding.)"]

    md += ["", "## I. Agreement with Full", "", "| condition | same answer as Full | items whose score changed |", "|---|---|---|"]
    for m in ("fastv", "random"):
        tc, tf = cond[f"textvqa-{m}"], full["textvqa"]
        same = sum(bool(tf[i]["extracted_answer"]) and bool(tc[i]["extracted_answer"])
                   and vqa_normalize(tf[i]["extracted_answer"]) == vqa_normalize(tc[i]["extracted_answer"]) for i in tf)
        md.append(f"| textvqa-{m} | {same} of 100 (normalised text) | {sum(abs(tc[i]['score'] - tf[i]['score']) > 1e-9 for i in tf)} |")
    for m in ("fastv", "random"):
        rc = cond[f"refcoco-{m}"]
        agree = sum(fr[i]["parsed"] and rc[i]["parsed"] and box_iou(fr[i]["box_rel"], rc[i]["box_rel"]) >= 0.5 for i in ids)
        md.append(f"| refcoco-{m} | {agree} of 100 (box IoU with Full's ≥ 0.5) | {sum(rc[i]['score'] != fr[i]['score'] for i in ids)} |")

    md += ["", "## J. Traces that say the named object is not in the image (RefCOCO)", "",
           "A fixed phrase list (`ABSENT` above) over the thinking part; every match below was read by hand.", "",
           "| condition | traces with a match | among wrong answers | among right answers |", "|---|---|---|---|"]
    found = []
    for c, rows, d_ in (("full", fr, E16 / "t-refcoco-full"), ("fastv", fv, E17 / "t-refcoco-fastv"),
                        ("random", rd, E17 / "t-refcoco-random")):
        tx = texts(d_)
        hit = {}
        for i, t in tx.items():
            mt = ABSENT.search(t.split("</think>")[0])
            if mt:
                hit[i] = t.split("</think>")[0][max(0, mt.start() - 70):mt.end() + 30].replace("\n", " ").replace("|", "/")
        wrong = {i for i in rows if rows[i]["score"] < 1}
        md.append(f"| {c} | {len(hit)} | {len(set(hit) & wrong)} of {len(wrong)} | {len(set(hit) - wrong)} of {100 - len(wrong)} |")
        found += [(c, i, rows[i], s) for i, s in sorted(hit.items())]
    if found:
        md += ["", "| condition | item | score | share of the box kept | context |", "|---|---|---|---|---|"]
        md += [f"| {c} | {i} | {r['score']:.0f} | {r.get('cover_box', 1.0):.2f} | …{s}… |" for c, i, r, s in found]

    md += ["", "## K. Wall time and tokens (for planning G19 to G21)", "",
           "| condition | run seconds | output tokens | tokens per second | capped traces | share of tokens in capped traces |",
           "|---|---|---|---|---|---|"]
    starts, ends = [], []
    for c, d_ in (("t-refcoco-full", E16), ("t-textvqa-full", E16), ("t-refcoco-fastv", E17), ("t-refcoco-random", E17),
                  ("t-textvqa-fastv", E17), ("t-textvqa-random", E17)):
        rows = list(load(d_ / c).values())
        meta = json.loads((d_ / c / "meta.json").read_text())
        tok = sum(r["output_tokens"] for r in rows)
        sec = sum(r["wall_clock_s"] for r in rows)
        capped = sum(r["output_tokens"] for r in rows if r["hit_cap"])
        md.append(f"| {c} | {meta['seconds']:.0f} | {tok} | {tok / sec:.1f} | {sum(r['hit_cap'] for r in rows)} | {capped / tok:.2f} |")
        if d_ == E17:
            starts.append(meta["attempts"][0]["started"])
            ends.append(meta["attempts"][-1]["ended"])
    est = json.loads((E16 / "analysis.summary.json").read_text()).get("gate/est_hours", {})
    from datetime import datetime
    wall = (datetime.fromisoformat(max(ends)) - datetime.fromisoformat(min(starts))).total_seconds() / 3600
    md += ["", f"E017's four conditions ran together in {wall:.1f} h of wall time; E016's analysis estimated "
           f"{est.get('G18', '?')} h from Full's seconds per item. Tokens per second are close to Full's: the pruned runs",
           "take longer because they write more tokens, most of them in the few traces that reach the 8,192-token cap.",
           f"E016's estimates for the later gates (G19 {est.get('G19', '?')} h, G20 {est.get('G20', '?')} h, "
           f"G21 {est.get('G21', '?')} h) are likely low by a similar factor."]
    return md


if __name__ == "__main__":
    text = main()
    OUT.write_text(text)
    print(text)
