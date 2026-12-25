# E028: Is grounding frozen at the prompt? Benchmark or model

- **Created:** 2026-12-25 · **Status:** ☐ pre-registered and built, not run · **Gate:** G28 · **Resolves:** Q34
- **Design:** the agent's, asked for by the human, who approved the cutoffs (10 and 15 points) on 2026-12-25, before any run.
- **Provenance:** [provenance.yaml](provenance.yaml) · **Config:** [config.gate.yaml](config.gate.yaml)

## Pre-registration (written and approved 2026-12-25, before any run)

**Why.** Ghazanfari et al. (arXiv 2612.18988, AAAI 2027) hide the image from the generated tokens of ten non-thinking VLMs and
lose about 3 points on MMStar. They conclude that grounding is frozen at the prompt. The same mask costs our thinking models 35
points (8B, E026) and 46 points (4B, E013) on MathVerse. Model and benchmark both differ, so nobody can say which one matters.

**Question.** Does the need for the image while reasoning come from the benchmark, from the thinking model, or from both?

**Hypotheses.**
- **H-bench (the human's):** their benchmarks do not need reasoning. On a benchmark that does, a non-thinking model needs the image
  during generation too.
- **H-model:** thinking training makes a model go back to the image, also on their benchmark.

**The four boxes** (Qwen3-VL-4B, which decides).

| | MMStar (theirs) | MathVerse Vision Dominant |
|---|---|---|
| Instruct, asked to reason | expected small, as they report | **tests H-bench** |
| Thinking | **tests H-model** | expected large, as in E013 and E026 |

**Conditions in every box.**
- `full`: the whole image.
- `img-0`: the prompt reads the image, no generated token can (E026's mask, and theirs).
- `blank`: a gray image of the same size.

**Sample.** 200 items per benchmark, the same for every model and condition.
- MathVerse: problems 301 to 500 of the test split. No earlier experiment uses them.
- MMStar: 200 of its 1,500 items, drawn once with seed 0 before any run.

**Decoding.** Greedy. Cap 8,192 tokens for both models. Both get the same instruction to reason
first: MathVerse's own prompt, and its wording on MMStar.

**Measure.** Cost = accuracy(`full`) − accuracy(`img-0`), paired by item, bootstrap 95 % CI. A trace that reaches the cap counts as
wrong, for every model.

| Label of a box | Rule |
|---|---|
| large | the CI is wholly above 10 points |
| small | the CI is wholly below 15 points |
| unclear | otherwise |

**Verdict (G28).** Read in this order.
1. Instruct on MMStar is not small, or Thinking on MathVerse is not large: `setup`. Neither known result repeated, so stop and find out why.
2. Either test box is unclear: `unclear`.
3. Otherwise:

| Instruct on MathVerse | Thinking on MMStar | Verdict |
|---|---|---|
| large | small | `benchmark`: H-bench holds |
| small | large | `model`: H-model holds |
| large | large | `either`: each one is enough |
| small | small | `both`: only the two together |

All four are results, and each is reported. G28 passes on any of them. It fails on `setup` or `unclear`.

**Second family.** GLM-4.1V-9B-Thinking on both benchmarks, same items and conditions. Reported, not deciding. It has no Instruct
version, so it can only repeat the Thinking row. A claim about thinking models in general needs both of its labels to match Qwen's.

**Reported, not deciding.**
- The two direct contrasts, with CIs: Instruct's cost on MathVerse minus MMStar, and Thinking's minus Instruct's on each benchmark.
- **Answer format.** MMStar is all multiple choice and MathVerse is not. Labels are read again on MathVerse's multiple-choice items
  alone. If a label changes, the text says that format may explain it.
- Share of the image's gain the prompt already secures: (`img-0` − `blank`) / (`full` − `blank`).
- Trace length, finished traces, cost by MMStar category.

**Qualitative examples.** Picked by rule, not by hand: in each box, the first five items in sample order that go from right to wrong
when the image is hidden, and the first five that go from wrong to right. All are kept, also those that do not fit the story.

**Resolution.** With 200 items a cost has a standard error of about 3 to 4 points. A true cost of 3 is labelled small 81 to 96 % of the time. A true
cost of 25 is labelled large at least 94 % of the time. Between about 8 and 20 the label is often `unclear`.

**Limits.**
- One thinking and one non-thinking model decide. They may differ in more than thinking.
- MMStar and MathVerse differ in more than difficulty.
- One greedy run per condition. Long traces do not repeat exactly (Q26).
- Thinking on MathVerse is not a blind prediction: E013 and E026 already show the loss on other problems.

**Cost.** The Qwen Thinking runs on MathVerse are about 8 h of wall time with four jobs, scaled from E013. The rest is not measured, and
the smoke will show it. Above 24 GPU-hours it needs the human's approval.

## Built and checked (2026-12-25, no real weights)

- `run.py`, the MMStar loader (revision `bc98d668`), an `offset` for picking MathVerse problems 301 to 500, and the G28 analysis with
  `examples.md`.
- **A scoring trap, fixed.** The MathVerse scorer gives an output without `</think>` no answer, so every Instruct answer would have
  scored zero. Instruct outputs are now read whole. All 9,281 saved rows of earlier runs keep their verdicts.
- Unit tests cover every verdict, the sample, the scoring and the runner's setup of all 18 conditions.
- **Dry run, 2026-12-26:** `./ck dryrun E028` passed on the laptop (18 conditions, CPU, tiny models), and `pytest -q`
  passed (376 tests). The server smoke has not run.

## Runs

| Run dir | Date | Notes |
|---|---|---|
| | | |

## Results

## Gate decision
Not decided.
