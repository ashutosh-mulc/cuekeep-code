"""G36 (E036): which look-ups survive when the image is hidden from everything the model writes?

Each row is one picture with four questions (cuekeep.data.lookups) at up to four access levels
(cuekeep.analysis.lookup_access). A look-up is right when the right letter is the most likely of all letters, given the
right lines before it. Shares are over look-ups, and the intervals resample whole pictures.

The groups that decide, all with the image hidden from the last prompt token on:
    list        the eight look-ups that the question asks for one by one
    mentioned   links 2 to 8 of the route whose box the prompt mentions
    others      links 2 to 8 of the route whose box it does not mention (the same prompts and pictures)
    list_tail   list, with the image also hidden from the last sentence of the prompt

One verdict per model, the first rule that fits:
    invalid                  the model cannot read the picture, or guessing alone does too well
    prompt_holds_little      list under `half`
    looks_ahead              others at `kept` or more, so dependent look-ups are not lost
    mention_rescues          mentioned at `kept` or more, and at least `gain` above others with the interval above 0
    there_but_unused         list_tail at `kept` or more, and mentioned at `lost` or less
    mixed                    anything else

The gate passes when both deciding models give mention_rescues or both give there_but_unused, because each of these says
which method to build."""

from __future__ import annotations

from typing import Any

import numpy as np

Rows = list[dict[str, Any]]
BUILD = ("mention_rescues", "there_but_unused")
LATER = range(1, 8)  # links 2 to 8. The first link is always named


def _hits(row: dict[str, Any], question: str, access: str) -> list[int]:
    q = row["questions"][question]
    said, gold = q["access"][access]["said"], q["gold"]
    if len(said) != 8 or len(gold) != 8:
        raise ValueError(f"{row['id']}, {question}, {access}: expected eight look-ups")
    return [int(a == b) for a, b in zip(said, gold)]


def _count(row, question, access, links, mentioned=None) -> tuple[int, int]:
    """Right look-ups and look-ups, over some links and, if asked, only those that are (not) mentioned."""
    hit, said = _hits(row, question, access), row["questions"][question]["mentioned"]
    use = [j for j in links if mentioned is None or said[j] == mentioned]
    return sum(hit[j] for j in use), len(use)


GROUPS = {
    **{f"visible_{q}": (q, "visible", range(8), None) for q in ("list", "chain", "bare", "all")},
    "floor_list": ("list", "never", range(8), None),
    "floor_mentioned": ("chain", "never", LATER, 1),
    "floor_others": ("chain", "never", LATER, 0),
    "floor_bare": ("bare", "never", LATER, None),
    "floor_all": ("all", "never", LATER, None),
    "list": ("list", "hidden", range(8), None),
    "list_tail": ("list", "tail", range(8), None),
    "first": ("chain", "hidden", [0], None),
    "mentioned": ("chain", "hidden", LATER, 1),
    "mentioned_tail": ("chain", "tail", LATER, 1),
    "others": ("chain", "hidden", LATER, 0),
    "bare": ("bare", "hidden", LATER, None),
    "all": ("all", "hidden", LATER, None),
    **{f"bare_link{j + 1}": ("bare", "hidden", [j], None) for j in range(8)},
}


def shares(rows: Rows, n_boot: int = 10000, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """Every group's share in percent with its 95 % interval, and the two differences that are read."""
    n = np.array([[_count(r, *GROUPS[g]) for g in GROUPS] for r in rows], dtype=float)  # [picture, group, 2]
    pick = np.random.default_rng(seed).integers(len(rows), size=(n_boot, len(rows)))
    counts = np.stack([np.bincount(p, minlength=len(rows)) for p in pick])  # how often each picture was drawn
    total, boot = n.sum(0), np.einsum("bp,pgk->bgk", counts, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        point, boot = 100 * total[:, 0] / total[:, 1], 100 * boot[..., 0] / boot[..., 1]
    at = {g: i for i, g in enumerate(GROUPS)}

    def with_ci(value, draws):
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        return float(value), float(lo), float(hi)

    out = {g: with_ci(point[i], boot[:, i]) for g, i in at.items()}
    for name, a, b in (("gain", "mentioned", "others"), ("mentioned_minus_list", "mentioned", "list")):
        out[name] = with_ci(point[at[a]] - point[at[b]], boot[:, at[a]] - boot[:, at[b]])
    return out


def verdict(s: dict[str, tuple[float, float, float]], g: dict[str, Any]) -> tuple[str, list[str]]:
    """The label of one model, and which deciding shares have an interval that contains their cutoff."""
    bad = [f"{k} {s[k][0]:.0f} %" for k in s if k.startswith("visible_") and s[k][0] < g["visible_min"]]
    bad += [f"{k} {s[k][0]:.0f} %" for k in s if k.startswith("floor_") and s[k][0] > g["floor_max"]]
    if bad:
        return "invalid", bad
    if s["list"][0] < g["half"]:
        label, used = "prompt_holds_little", [("list", "half")]
    elif s["others"][0] >= g["kept"]:
        label, used = "looks_ahead", [("list", "half"), ("others", "kept")]
    elif s["mentioned"][0] >= g["kept"] and s["gain"][0] >= g["gain"] and s["gain"][1] > 0:
        label, used = "mention_rescues", [("list", "half"), ("others", "kept"), ("mentioned", "kept"), ("gain", "gain")]
    elif s["list_tail"][0] >= g["kept"] and s["mentioned"][0] <= g["lost"]:
        label, used = "there_but_unused", [("list", "half"), ("list_tail", "kept"), ("mentioned", "lost")]
    else:
        label, used = "mixed", [("list", "half"), ("mentioned", "kept"), ("mentioned", "lost"), ("list_tail", "kept")]
    return label, [f"{k} against {g[c]}" for k, c in used if s[k][1] <= g[c] <= s[k][2]]


def analyze_g36(rows: dict[str, Rows], g: dict[str, Any], dirs=None) -> tuple[str, dict[str, Any]]:
    """The verdict per model, the gate, and the tables."""
    names, summary = g["names"], {}
    res, labels, near = {}, {}, {}
    for c in names:
        if rows.get(c):
            res[c] = shares(rows[c], int(g["n_boot"]), int(g["seed"]))
            labels[c], near[c] = verdict(res[c], g)
    short = [c for c in g["deciding"] if len(rows.get(c) or []) < int(g["n_items"])]
    deciding = [labels.get(c) for c in g["deciding"]]
    if short:
        overall = "incomplete"
    elif "invalid" in deciding:
        overall = "invalid"
    else:
        overall = deciding[0] if len(set(deciding)) == 1 else "families_differ"
    ok = overall in BUILD
    summary.update({"gate/verdict": overall, "gate/pass": ok})

    def line(title, key):
        return f"| {title} | " + " | ".join("{:.0f} [{:.0f}, {:.0f}]".format(*r[key]) for r in res.values()) + " |"

    md = ["# G36: which look-ups survive when the image is hidden from everything the model writes?", ""]
    md += [f"**Verdict: `{overall}`. Gate {'passed' if ok else 'not passed'}.**", ""]
    if short:
        md += [f"Not complete: {', '.join(f'{c} has {len(rows.get(c) or [])} of {g["n_items"]}' for c in short)}.", ""]
    for c, r in res.items():
        note = f" Close to a cutoff: {'; '.join(near[c])}." if near[c] and labels[c] != "invalid" else ""
        note = f" Failed: {'; '.join(near[c])}." if labels[c] == "invalid" else note
        md.append(f"- {names[c]}: `{labels[c]}`, {len(rows[c])} pictures.{note}")
        summary[f"{c}/verdict"], summary[f"{c}/near_cutoff"] = labels[c], near[c]
        summary.update({f"{c}/{k}": [round(x, 2) for x in v] for k, v in r.items()})
    if not res:
        return "\n".join(md) + "\n", summary
    head = ["| Right look-ups, % [95 % CI] | " + " | ".join(names[c] for c in res) + " |", "|---" * (len(res) + 1) + "|"]
    md += ["", "## Image hidden from everything the model writes", "", *head]
    md += [
        line("asked one by one (`list`)", "list"),
        line("route, first link", "first"),
        line("route, later links, box mentioned (`mentioned`)", "mentioned"),
        line("route, later links, box not mentioned (`others`)", "others"),
        line("**mentioned minus others**, points", "gain"),
        line("mentioned minus list, points", "mentioned_minus_list"),
        line("route with nothing mentioned, later links", "bare"),
        line("route with all boxes mentioned, later links (`all`)", "all"),
    ]
    md += ["", "## Hidden from the prompt's last sentence on as well", "", *head]
    md += [line("asked one by one (`list_tail`)", "list_tail"), line("route, box mentioned", "mentioned_tail")]
    md += ["", "## How far ahead does the prompt work? (nothing mentioned, by link)", "", *head]
    md += [line(f"link {j}", f"bare_link{j}") for j in range(1, 9)]
    md += ["", "## Checks", "", *head]
    md += [line(f"image visible, {k[8:]}", k) for k in GROUPS if k.startswith("visible_")]
    md += [line(f"no word sees the image, {k[6:]}", k) for k in GROUPS if k.startswith("floor_")]
    return "\n".join(md) + "\n", summary


ANALYZERS = {"G36": analyze_g36}
