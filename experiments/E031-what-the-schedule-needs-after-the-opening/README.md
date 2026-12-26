# E031: What the schedule needs after the opening

- **Created:** 2026-12-26 · **Status:** ☐ pre-registered and built, not run · **Gate:** G31 · **Requires:** G25, and E025's finished runs
- **Design:** the agent's, approved by the human on 2026-12-26 ([research/experiment_design_case.md](../../research/experiment_design_case.md)).
- **Provenance:** [provenance.yaml](provenance.yaml) · **Config:** [config.gate.yaml](config.gate.yaml)

## Pre-registration (written 2026-12-26)

**When this was written.** After E025 had started on the server and before any E025 result was read. None of E025's results had
been brought to the repository. No E031 run existed.

**Why.** The schedule keeps the whole image for the prompt and the first 256 generated tokens, and a third of it afterwards. Two
simpler methods might do as well: no image after the opening, or one smaller image throughout. E025 tests neither.

**Questions.**
- **D2.** Is any image needed after the opening?
- **D3.** Is a smaller image just as good?

**Conditions.** Qwen3-VL-4B-Thinking decides. GLM-4.1V-9B-Thinking is reported only.

| Condition | Model | Problems | What the model sees |
|---|---|---|---|
| `q-drop256` | Qwen | 300 test | the whole image for the prompt and the first 256 steps, then no image, in all layers |
| `q-small` | Qwen | 300 test | a downsized image, at the mean share that E025's `sched256` saw over the first 8,192 steps |
| `g-sched256` | GLM | 100 dev | the schedule: the whole image for the prompt and 256 steps, then FastV keeps a third (layer 2) |
| `g-drop256` | GLM | 100 dev | as `q-drop256` |
| `g-small` | GLM | 100 dev | a downsized image, at the mean share that `g-sched256` saw over the first 8,192 steps |

**Reference runs.** E025's `full`, `sched256`, `fastv-matched` and `prompt-matched` under `runs/E025-protect-the-opening-main/`.
They are never rerun here. All four are required: without them finished, the analysis is incomplete.

**Sample.** Qwen: the 300 MathVerse Vision Dominant test problems of E025. GLM: the 100 dev problems of E024.

**Settings.** As E025: greedy, at most 16,384 tokens, the same pinned Qwen revision, MathVerse revision, version and prompt field.
GLM has the model block, pinned revision and answer format of E030. The per step attention log of E025 is left out. It does not
change what is generated.

**The one rule.** A difference "a minus b" is **shown** when its 95 % CI is above 0 and exact McNemar p < 0.05, at the cap of 8,192
tokens, paired by problem. A trace longer than the cap counts as wrong. Anything else is **not shown**, and is never read as "no
difference".

**D2, is any image needed after the opening?**

| What is shown | Label |
|---|---|
| `sched256` minus `q-drop256` | `keep_third` |
| `q-drop256` minus `sched256` | `drop_it` |
| neither | `neither`: report the interval. The recommendation stays with the third |

**D3, is a smaller image just as good?** First D1 is computed from E025's runs, with the rule of
[E025's Amendment 3](../E025-protect-the-opening-main/README.md) and the same code. It names the method M that `q-small` is
compared with. Here D1 needs only the four reference runs. E025's `dstp` and `fastv33` do not enter it, so E031 can read D1 when
one of those two is unfinished, although E025's own analysis then prints `not_read`. In that case E025's reading governs what runs
next, and E031's is provisional until E025 is complete. The budget limit is Amendment 3's: D1 is `not_read` when the visible share
of `fastv-matched` or of `prompt-matched` differs from `sched256`'s by more than 0.01.

| D1 | M | D3 |
|---|---|---|
| `opening` or `not_separated` | `sched256` | read the next table |
| `prompt` | `prompt-matched` | read the next table |
| `no_effect_shown` | none | `no_method` |
| `not_read` | none | `not_read` |

| First line that applies | Budget guard | Label |
|---|---|---|
| M minus `q-small` is shown | share of `q-small` at least share of M minus 0.01 | `method_over_small` |
| `q-small` minus M is shown | share of `q-small` at most share of M plus 0.01 | `small_over_method` |
| neither is shown | none | `not_shown` |

- The budget guard compares `q-small`'s mean visible share with M's mean share over the first 8,192 steps. It is one sided, in the
  direction that matters for each label. A shown difference whose guard fails is labelled `budget_mismatch`.
- `sched256` minus `q-small` and `prompt-matched` minus `q-small` are both printed, whatever D1 says.

**What D2 and D3 decide.** `keep_third`: the schedule keeps its third. `drop_it`: it can drop the image after the opening.
`method_over_small`: we may propose M as a method. `small_over_method`: we recommend resizing. `not_shown`: no method claim, and
`q-small` is reported beside M. D3 compares methods. The claim about timing rests on D1 alone.

**GLM, reported only.** `g-sched256` minus `g-drop256` and `g-sched256` minus `g-small`, with the same shown labels. The analysis
also gives them the D2 and D3 labels, with `g-sched256` as the method whatever D1 says. A missing GLM arm never blocks.

**What counts as complete (G31).**
- `q-drop256` and `q-small` each have 300 rows, with the same problem ids as E025's `sched256`.
- Every reference run is finished and has the same ids.
- The rows of `q-drop256` show that the image was hidden: `mask_from_step` is 256, and every trace longer than 256 tokens has
  masked calls.
  The analysis takes the 256 from E025's `sched256` rows (`pruned_from_step`), so the two arms must share one opening length.
- The rows of `q-small` show that the image was smaller: `visual_tokens` is below `full_visual_tokens`.
- An arm that did not do its intervention never counts. A missing or unfinished reference gives `incomplete` with the reason.

`gate/pass` means **readable**: the deciding arms and the references are complete. D2 and D3 are findings, not pass conditions.
When G31 is incomplete, D2 and D3 are both `not_read`, even if the runs one of them needs are there.

**Also reported,** for each condition: accuracy at 8,192, finished traces, mean trace length, visible share, and the share of
traces longer than 256 tokens.

**On incomplete.** The unfinished arm is run again with the same settings. No other opening length, share or sample replaces these.

**Resolution.** At 300 problems the standard error of a paired difference is about 2.6 points if a fifth of the pairs differ, so a
true gap under about 7 points will often not be shown. At 100 problems (GLM) it is about 4.5 points.

**Limits.**
- One benchmark, MathVerse Vision Dominant, whose images are small.
- One greedy run per condition. Long traces do not repeat exactly (Q26). The reference runs were made earlier, in other processes.
- `q-small` gives every problem the same share. The schedule's share depends on the trace length: short traces see more of the
  image. So D3 compares methods, not timing.
- The share is counted over generated steps only. M reads the whole image in the prompt and `q-small` does not, so at the same
  share `q-small` gets less of the image in total.
- `q-small` really shrinks the KV cache and the encoder's work. The masks of the other arms save nothing. No memory or speed is
  measured here.
- The 256 steps were read from E015's replays of the dev problems. GLM's arms run on dev problems (E024's), and 256 was not
  chosen for GLM.
- GLM has no whole image run and no even pruning run, so its arms cannot say whether the schedule itself helps on GLM.
- E025's 300 problems are used again. D2 and D3 are further questions on the same sample.
- D2 and D3 are not corrected for multiple comparisons.
- The downsized image is rounded to whole tokens. On E025's 300 images the mean realised share is within 0.003 of the target for
  ratios 0.38 to 0.46 (computed on the laptop from the image sizes).

**Cost.** About 40 job-hours for the two Qwen arms and about 20 for the three GLM arms, scaled from E025's estimate and not
measured. This is above 24 GPU hours, so the human approves it before it runs. `q-small` needs E025's `sched256` finished and the
analysis needs all four references, so E031 runs after E025.

## Built and checked (2026-12-26, no real weights)

- The arms use conditions the runner already had (`region_mask`, `downsample`, `fastv`). The small arms take their share from
  another run (`token_ratio_from_run`). The analysis is in `cuekeep/eval/schedule_design_analysis.py`, and D1 in
  `cuekeep/eval/schedule_analysis.py`.
- **Dry run.** `./ck dryrun E031` passed on the laptop (E025's six conditions, then these five, CPU, tiny models, the opening at
  step 6). `q-drop256` and `g-drop256` hid the image from step 6, `q-small` and `g-small` had fewer visual tokens than the full
  image, and the G31 analysis was readable. The tiny models get nothing right, so it reaches no D3 comparison. The unit tests in
  `tests/test_schedule_design_analysis.py` cover those.
- **Downsizing on real images.** With both real image processors and no model, at ratios 0.38 to 0.46: every image landed on its
  target grid and got smaller, and the mean realised share was within 0.003 of the target for Qwen on the 300 problems and for GLM
  on its 100.
- The `smoke` block ran on the laptop with tiny models on the real MathVerse. The server smoke has not run.

## Runs

| Run dir | Date | Notes |
|---|---|---|
| | | |

## Results

## Gate decision
Not decided.
