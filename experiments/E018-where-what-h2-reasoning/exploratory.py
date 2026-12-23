"""E018, exploratory follow-ups (decided 2026-12-22, after the results, NOT pre-registered, they decide nothing).

Why: G19 failed because counting and chart reading lose as much as RefCOCO. These ask what those losses are made
of, from the raw outputs:

  A. ChartQA generation length: tokens, cap hits and repetition. A capped trace "loops" by the same check as
     G14's (`gate_analysis.repeated_ngram_share`): at least half of the 8-grams in its last 1,000 tokens repeat
     an earlier one. Needs the Qwen3-VL tokenizer from the local Hugging Face cache.
  B. ChartQA under FastV: how many of the items lost against Full are capped, and the accuracy change on the
     items that finish (a subset selected by the condition itself, so it is conditional and not a causal effect).
  C. CountBenchQA errors: too low and too high.
  D. All eight cells: FastV minus Random, paired (the gate reports FastV minus Full).

Usage (from the repo root): python experiments/E018-where-what-h2-reasoning/exploratory.py
Reads the curated rows of E016 (Full), E017 and E018, and writes
experiments/E018-where-what-h2-reasoning/results/exploratory.md."""
from __future__ import annotations

import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cuekeep.eval.gate_analysis import repeated_ngram_share  # noqa: E402
from cuekeep.eval.wherewhat_scoring import needs_rescoring, rescore_row  # noqa: E402

E16 = REPO / "experiments/E016-where-what-floor/results"
E17 = REPO / "experiments/E017-where-what-h1-split/results"
E18 = REPO / "experiments/E018-where-what-h2-reasoning/results"


def rows(folder: Path) -> dict:
    """{id: row}, with the current scorer applied where its rules changed (decision 0014)."""
    out, tx = {}, None
    for line in open(folder / "results.jsonl"):
        r = json.loads(line)
        if needs_rescoring(r):
            tx = tx if tx is not None else texts(folder)
            r = rescore_row(r, tx[r["id"]])
        out[r["id"]] = r
    return out


def texts(folder: Path) -> dict:
    with gzip.open(folder / "outputs.jsonl.gz", "rt") as f:
        return {(o := json.loads(line))["id"]: o["text"] for line in f}


def loops(text: str, tok) -> bool:
    return repeated_ngram_share(tok(text, add_special_tokens=False)["input_ids"], 8, 1000) >= 0.5


def acc(r: dict, ids) -> float:
    return 100.0 * sum(float(r[i]["score"]) for i in ids) / len(ids)


def folder(model: str, task: str, cond: str) -> Path:
    if cond == "full":
        return E16 / f"{model}-{task}-full"
    base = E17 if model == "t" and task in ("refcoco", "textvqa") else E18  # E017 ran Thinking only
    return base / f"{model}-{task}-{cond}"


def main() -> None:
    """Build the exploratory report of E018."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-4B-Thinking", local_files_only=True)
    lines = ["## E018 exploratory (not pre-registered; decides nothing)", ""]

    lines += ["### A. ChartQA generation length", "",
              "| model | condition | median tokens | mean tokens | capped % | capped traces that loop |", "|---|---|---|---|---|---|"]
    for m, name in (("t", "Thinking"), ("i", "Instruct")):
        for c in ("full", "fastv", "random"):
            d = folder(m, "chartqa", c)
            r, tx = rows(d), texts(d)
            n_tok = [int(x["output_tokens"]) for x in r.values()]
            capped = [i for i, x in r.items() if str(x["hit_cap"]) == "True"]
            lines.append(f"| {name} | {c} | {st.median(n_tok):.0f} | {st.mean(n_tok):.0f} | {100 * len(capped) / len(r):.0f} "
                         f"| {sum(loops(tx[i], tok) for i in capped)}/{len(capped)} |")

    lines += ["", "### B. ChartQA, FastV against Full", "",
              "| model | lost items | of them capped | finished items: n, Full, FastV, difference |", "|---|---|---|---|"]
    for m, name in (("t", "Thinking"), ("i", "Instruct")):
        full, fv = rows(folder(m, "chartqa", "full")), rows(folder(m, "chartqa", "fastv"))
        assert full.keys() == fv.keys()
        lost = [i for i in full if float(full[i]["score"]) > float(fv[i]["score"])]
        capped = sum(str(fv[i]["hit_cap"]) == "True" for i in lost)
        done = [i for i in full if str(fv[i]["hit_cap"]) != "True"]
        lines.append(f"| {name} | {len(lost)} | {capped} | {len(done)}, {acc(full, done):.1f}, {acc(fv, done):.1f}, "
                     f"{acc(fv, done) - acc(full, done):+.1f} |")

    lines += ["", "### C. CountBenchQA errors", "",
              "| model | condition | wrong | too low | too high | no number |", "|---|---|---|---|---|---|"]
    for m, name in (("t", "Thinking"), ("i", "Instruct")):
        for c in ("full", "fastv", "random"):
            r = rows(folder(m, "countbench", c))
            low = high = none = 0
            for x in r.values():
                if float(x["score"]) >= 1:
                    continue
                got = re.sub(r"[^\d.\-]", "", str(x["extracted_answer"]))
                try:
                    value, gold = float(got), float(x["gold"])
                except ValueError:
                    none += 1
                    continue
                low += value < gold
                high += value > gold
            wrong = sum(float(x["score"]) < 1 for x in r.values())
            lines.append(f"| {name} | {c} | {wrong} | {low} | {high} | {none} |")

    lines += ["", "### D. All cells: accuracy (%) and FastV minus Random (points)", "",
              "| model | task | Full | FastV | Random | FastV − Random |", "|---|---|---|---|---|---|"]
    for m, name in (("t", "Thinking"), ("i", "Instruct")):
        for task in ("refcoco", "textvqa", "countbench", "chartqa"):
            r = {c: rows(folder(m, task, c)) for c in ("full", "fastv", "random")}
            ids = list(r["full"])
            assert all(set(x) == set(ids) for x in r.values())
            v = {c: acc(x, ids) for c, x in r.items()}
            lines.append(f"| {name} | {task} | {v['full']:.1f} | {v['fastv']:.1f} | {v['random']:.1f} "
                         f"| {v['fastv'] - v['random']:+.1f} |")
    (E18 / "exploratory.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
