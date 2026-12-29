"""E032: the pre-registered readings (README.md), from the rows that replay.py wrote.

    python experiments/E032-prompt-or-opening-replay/analyze.py runs/E032-prompt-or-opening-replay/<run folder>

Reads every rows_*.jsonl in the folder, writes summary.json and analysis.md next to them. Numpy only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MARGIN, BOOT, REACH = 0.10, 4000, 64
MIN_N = {"Qwen": 50, "GLM": 25}


def table(rows, arms, key, start):
    """{arm: K per problem} over the problems whose thinking reaches start + 64 steps."""
    use = [r for r in rows if r["think_end"] >= start + REACH]
    return {a: np.array([r["arms"][a][key] for r in use], dtype=float) for a in arms}, len(use)


def with_ci(f, n, seed=0):
    """f(all problems) and its 95 % interval over resampled problems. f takes an index array."""
    if n == 0:
        return float("nan"), [float("nan")] * 2
    rng = np.random.default_rng(seed)
    x = [f(rng.integers(0, n, n)) for _ in range(BOOT)]
    return float(f(np.arange(n))), [float(v) for v in np.percentile(x, [2.5, 97.5])]


def two_sided(d, ci, above, below):
    if d >= MARGIN and ci[0] > 0:
        return above
    if d <= -MARGIN and ci[1] < 0:
        return below
    return "not_separated"


def readings(rows, family, failed=0):
    """All readings for one model. `family` is "Qwen" or "GLM", `failed` the number of problems that gave no row."""
    arms = list(rows[0]["arms"])
    k, n = table(rows, arms, "from_E", 256)
    j, m = table(rows, arms, "from_2E", 512)
    k["rand"] = (k["rand0"] + k["rand1"]) / 2
    ratio = lambda t, a, b: (lambda i: t[a][i].sum() / t[b][i].sum())
    out = {"n": n, "n_from_2E": m, "failed": failed, "agree": float(np.mean([r["agree"] for r in rows])),
           "K": {a: float(v.mean()) for a, v in k.items()} if n else {}}
    q = {"schedule_over_fastv": ratio(k, "ww", "pp"), "prompt_alone": ratio(k, "wp", "pp"),
         "opening_alone": ratio(k, "po", "pp"), "R1": lambda i: (k["wp"][i].sum() - k["po"][i].sum()) / k["pp"][i].sum(),
         "R3": ratio(k, "rand", "ww"), "R4": ratio(k, "none", "ww"), "null_over_schedule": ratio(k, "null", "ww")}
    for name, f in q.items():
        out[name], out[name + "_ci"] = with_ci(f, n)
    late = {"opening_over_prompt": ratio(j, "ww", "wp"), "later_over_prompt": ratio(j, "late", "wp"),
            "R1_from_512": lambda i: (j["wp"][i].sum() - j["po"][i].sum()) / j["pp"][i].sum(),
            "R2": lambda i: (j["late"][i].sum() - j["ww"][i].sum()) / j["wp"][i].sum()}
    for name, f in late.items():
        out[name], out[name + "_ci"] = with_ci(f, m)
    need = MIN_N[family]
    bad = []
    if n < need:
        bad.append(f"only {n} problems, {need} needed")
    if failed > 0.10 * (failed + len(rows)):
        bad.append(f"{failed} of {failed + len(rows)} problems failed, more than 10 %")
    if not out["agree"] >= 0.98:
        bad.append(f"agreement {out['agree']:.3f} is below 0.98")
    if not out["null_over_schedule"] <= 0.10:
        bad.append(f"round-off floor is {out['null_over_schedule']:.3f} of the schedule's KL, above 0.10")
    if family == "Qwen" and not 0.3 <= out["schedule_over_fastv"] <= 0.7:
        bad.append(f"schedule over FastV is {out['schedule_over_fastv']:.2f}, outside 0.3 to 0.7")
    out["not_valid"] = bad
    lo, hi = out["R3_ci"]
    v = {"R1": two_sided(out["R1"], out["R1_ci"], "opening", "prompt"),
         "R2": two_sided(out["R2"], out["R2_ci"], "opening_special", "later_window_better") if m >= need else "not_used",
         "R3": "choice_matters" if out["R3"] >= 1.10 and lo > 1 else
               "any_third_does" if lo >= 0.90 and hi <= 1.10 else "unclear"}
    out["verdicts"] = {x: "not_used" for x in v} if bad else v
    return out


def split_readings(rows, family, valid):
    """Amendment 1, from step 256: R1 with the fair arm pc in place of po (R1c), and where the prompt's part sits (R5).
    None for rows without the split arms (the Kaggle runs)."""
    if not all("pc" in r["arms"] for r in rows):
        return None
    k, n = table(rows, list(rows[0]["arms"]), "from_E", 256)
    pp = lambda i: k["pp"][i].sum()
    diff = lambda a, b: (lambda i: (k[a][i].sum() - k[b][i].sum()) / pp(i))
    out = {"n": n}
    for name, f in {"R1c": diff("wp", "pc"), "opening_alone_fair": lambda i: k["pc"][i].sum() / pp(i),
                    "damaged_tokens": diff("po", "pc"), "prompt_part": diff("pc", "ww"), "image_part": diff("pk", "ww"),
                    "question_part": diff("pq", "ww"), "R5": diff("pk", "pq")}.items():
        out[name], out[name + "_ci"] = with_ci(f, n)
    r5 = two_sided(out["R5"], out["R5_ci"], "image_tokens", "question_words")
    if not out["prompt_part_ci"][0] > 0:
        r5 = "no_prompt_part"
    out["verdicts"] = {"R1c": two_sided(out["R1c"], out["R1c_ci"], "opening", "prompt"), "R5": r5}
    if not valid:
        out["verdicts"] = {x: "not_used" for x in out["verdicts"]}
    return out


def main(folder):
    """Reads the Kaggle copies (rows_*.jsonl, failed_*.jsonl) and the server's condition folders (replay-*/results.jsonl,
    failed.jsonl). The family is GLM for a name with "glm" in it, else Qwen."""
    folder = Path(folder)
    groups, lost = {}, {}
    server = [folder / "replay-qwen", folder / "replay-glm"]      # by name, so backups of older runs are left out
    for f in sorted(folder.glob("rows_*.jsonl")) + [d / "results.jsonl" for d in server if (d / "results.jsonl").exists()]:
        fam = "GLM" if "glm" in (f.name if f.name.startswith("rows_") else f.parent.name).lower() else "Qwen"
        for line in open(f):
            r = json.loads(line)
            groups.setdefault(fam, {})[r["id"]] = r
    for f in sorted(folder.glob("failed_*.jsonl")) + [d / "failed.jsonl" for d in server if (d / "failed.jsonl").exists()]:
        fam = "GLM" if "glm" in (f.name if f.name.startswith("failed_") else f.parent.name).lower() else "Qwen"
        lost.setdefault(fam, set()).update(json.loads(x)["order"] for x in open(f))
    if not groups:
        raise SystemExit(f"no rows_*.jsonl and no replay-*/results.jsonl in {folder}")
    res = {fam: readings(sorted(g.values(), key=lambda r: r["order"]), fam,
                         len(lost.get(fam, set()) - {r["order"] for r in g.values()})) for fam, g in groups.items()}
    res["general"] = {x: (res["Qwen"]["verdicts"][x] if len(groups) == 2 and
                          res["Qwen"]["verdicts"][x] == res["GLM"]["verdicts"][x] != "not_used" else None) for x in ("R1", "R2", "R3")}
    for fam, g in groups.items():
        res[fam]["amendment_1"] = split_readings(sorted(g.values(), key=lambda r: r["order"]), fam, not res[fam]["not_valid"])
    both = [res[fam]["amendment_1"] for fam in groups]
    if len(both) == 2 and all(both):
        res["general"].update({x: both[0]["verdicts"][x] if both[0]["verdicts"][x] == both[1]["verdicts"][x] != "not_used"
                               else None for x in ("R1c", "R5")})
    (folder / "summary.json").write_text(json.dumps(res, indent=1))
    L = ["# E032: prompt or opening (replay)", ""]
    for fam in groups:
        r = res[fam]
        c = lambda x: f"{r[x]:.3f} [{r[x + '_ci'][0]:.3f}, {r[x + '_ci'][1]:.3f}]"
        L += [f"## {fam}: {r['n']} problems from step 256, {r['n_from_2E']} from step 512", "",
              f"Problems that failed: {r['failed']}. Agreement with the trace {r['agree']:.4f}. Round-off floor over the schedule {c('null_over_schedule')}.",
              "Checks: " + ("all passed" if not r["not_valid"] else "; ".join(r["not_valid"])), "",
              "| ratio of summed KL | value [95 % CI] |", "|---|---|",
              f"| schedule / FastV, from 256 | {c('schedule_over_fastv')} |", f"| prompt whole / FastV, from 256 | {c('prompt_alone')} |",
              f"| opening whole / FastV, from 256 | {c('opening_alone')} |", f"| **R1** opening minus prompt, from 256 | {c('R1')} |",
              f"| the same, from 512 (reported only) | {c('R1_from_512')} |",
              f"| opening / prompt whole only, from 512 | {c('opening_over_prompt')} |",
              f"| later window / prompt whole only, from 512 | {c('later_over_prompt')} |", f"| **R2** opening minus later window | {c('R2')} |",
              f"| **R3** random third / FastV's third | {c('R3')} |", f"| **R4** no image / FastV's third | {c('R4')} |", "",
              "Mean KL from step 256: " + ", ".join(f"{a} {v:.5f}" for a, v in r["K"].items()), "",
              "Readings: " + ", ".join(f"{a} `{v}`" for a, v in r["verdicts"].items()), ""]
        if r["amendment_1"]:
            a1 = r["amendment_1"]
            c = lambda x: f"{a1[x]:.3f} [{a1[x + '_ci'][0]:.3f}, {a1[x + '_ci'][1]:.3f}]"
            L += ["Amendment 1, shares of FastV's KL from step 256:", "", "| | value [95 % CI] |", "|---|---|",
                  f"| opening whole / FastV, fair arm (pc) | {c('opening_alone_fair')} |",
                  f"| **R1c** opening minus prompt, fair arm | {c('R1c')} |",
                  f"| what the damaged tokens add to po | {c('damaged_tokens')} |",
                  f"| the pruned prompt's part (pc minus ww) | {c('prompt_part')} |",
                  f"| of it, only the kept image tokens pruned (pk minus ww) | {c('image_part')} |",
                  f"| of it, only the question's words pruned (pq minus ww) | {c('question_part')} |",
                  f"| **R5** image tokens minus question's words | {c('R5')} |", "",
                  "Readings: " + ", ".join(f"{a} `{v}`" for a, v in a1["verdicts"].items()), ""]
    L += ["General (both models give it): " + ", ".join(f"{a} {v or 'no'}" for a, v in res["general"].items()), ""]
    (folder / "analysis.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
