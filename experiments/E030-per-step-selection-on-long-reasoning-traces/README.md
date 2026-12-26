# E030: Per step selection on long reasoning traces

- **Created:** 2026-12-26 · **Status:** ☐ pre-registered and built, not run · **Gate:** G30 · **Requires:** G29
- **Design:** the agent's, after the human asked for a newer pruning baseline than FastV (2026-12-26). The thresholds are the
  agent's proposals, made before any run, for the human to review. The run also needs the human's approval for its cost.
- **Provenance:** [provenance.yaml](provenance.yaml) · **Config:** [config.gate.yaml](config.gate.yaml)

## Pre-registration (written 2026-12-26, before any run)

**Why.** VisionPulse (Xu et al., ICML 2026) differs from its FastV baseline in two ways at once. It chooses the image tokens again at
every decode step, and it leaves the prompt unpruned. The paper tests neither on its own. It does report long traces: on CharXiv RQ
(chart reasoning) the full model writes 4,068 tokens on average, and VisionPulse loses 0.3 points there at 10 % and 2.4 at 5 %
(Table 1). Its seven benchmarks do not include MathVerse, where hiding the image during the trace costs our thinking models 35 points
(8B, E026) and 46 points (4B, E013), and it has no condition that hides the image.

**Questions.**
1. Does VisionPulse at 10 % keep accuracy on MathVerse Vision Dominant?
2. At the same budget, the same layers and an unpruned prompt, does choosing again at every step beat choosing once?
3. At the same budget and layers, chosen once, does an unpruned prompt beat a pruned one?

**Conditions.** Qwen3-VL-4B-Thinking decides.

| Condition | Prompt | From decode step 1, layers 17 and above | Question it answers |
|---|---|---|---|
| `q-full` | whole image | whole image | reference |
| `q-vp10` | whole image | VisionPulse, 10 % setting | Q1 |
| `q-vp5` | whole image | VisionPulse, 5 % setting | reported |
| `q-stepk` | whole image | chosen at every step, a fixed number of tokens | Q2 |
| `q-oncek` | whole image | chosen once from the prompt's last token at layer 17 | Q2 and Q3 |
| `q-prefillk` | pruned too | chosen once, the same way | Q3 |
| `q-none` | whole image | no image | does the choice matter at all |
| `q-dstpbudget` | pruned | FastV from layer 2 at DSTP's budget from E025 | reported |

`q-stepk`, `q-oncek` and `q-prefillk` take each problem's budget from `q-vp10`: the share of image tokens that VisionPulse kept per
step on that problem, averaged over its steps. They keep that share rounded to a whole number of tokens. The average covers the
whole trace, also the part beyond the 8,192 cap at which accuracy is read. The three fixed budget conditions share one budget, so
Q2 and Q3 are not affected.

The same arms run on GLM-4.1V-9B-Thinking with layer 19 (the second family, reported, not deciding), except the 5 % and DSTP arms.

**Sample.** The first 150 problems of the MathVerse testmini Vision Dominant test split, the same as E026's and the first half of
E025's. Nothing was tuned on them for these methods. VisionPulse's settings are the paper's.

**Decoding.** Greedy, at most 16,384 tokens, accuracy read at 8,192 (a trace longer than the cap counts as wrong). The paper samples at
temperature 0.7, so these numbers are not comparable with its own.

**Verdicts (G30).** Accuracy at 8,192, paired over problems, with a bootstrap 95 % confidence interval.

| | Comparison | Label |
|---|---|---|
| Q1 | `q-full` minus `q-vp10` | `loses` if the interval's lower end is above 5 points, else `keeps` if its upper end is below 10, else `unresolved` |
| Q2 | `q-stepk` minus `q-oncek` | `helps` if the interval is above 0 and McNemar p < 0.05, `hurts` if below 0 and p < 0.05, else `unresolved` |
| Q3 | `q-oncek` minus `q-prefillk` | the same labels as Q2 |

**The comparison is readable** only if all of these hold, and G30 passes when they do.
- Every deciding condition finished all 150 problems.
- The pruned conditions hid tokens from the same first layer on, at every decode step. Those that leave the prompt whole
  did so in the same number of layers. If not, the verdict is `incomplete`.
- The budgets match: the mean share of the image kept at the pruned layers is within 0.01 of `q-vp10`'s for `q-stepk`, `q-oncek` and
  `q-prefillk`.
- The image matters after layer 17: the interval of `q-full` minus `q-none` is above 0. If not, the label is `no_room`, and the
  comparisons between the pruned conditions say nothing on this benchmark.

Any label of Q1 to Q3 is a result. Passing G30 does not mean that any method won.

**Expected.** These are guesses, and the verdicts do not depend on them. `q-none` will lose much accuracy, because in E015 hiding the
image in the top half of the layers reproduced 73 % of the effect of hiding it in all of them. Q1 is open: the paper reports small
losses, also on its long CharXiv RQ traces, but MathVerse is not one of its benchmarks. Q2 and Q3 are open. The paper's Table 2 also suggests that `q-stepk` will sit near `q-vp10`: on three of its
benchmarks, without ChartQA, a fixed 5 % budget per step scored 75.16 on average, against 75.54 for the budget that varies with the
step and 51.14 for FastV.

**Reported, not deciding.**
- `q-vp10` minus `q-stepk` (does the budget that varies with the step matter) and `q-vp10` minus `q-oncek`, and `q-full` minus `q-vp5`.
- Mean trace length and the share of traces over the cap.
- The share of the image seen at the pruned layers, and averaged over all layers. Layers below 17 see the whole image, so a kept share
  of 10 % from layer 17 is still about 52 % averaged over all 36 layers. Budgets at different layers cannot be compared directly.
- E025's runs (`dstp`, `fastv33`, `sched256`, `full`) on the same problems, if present, labelled exploratory.
- The accuracy at 16,384.

**Resolution.** With 150 paired problems a 95 % interval is roughly 7 to 9 points on each side. A true Q1 loss between about 2 and 12
points will often read `unresolved`, and so will most differences between pruned conditions under about 8 points.

**On fail.** An unfinished condition or a budget mismatch is fixed and that condition is run again. `no_room` is reported as a result.

**If G29 passes only under its rescue.** E030 then takes the rescue's layers, as a dated change to the config before any E030 run.
The VisionPulse conditions get `start_layer` 18 with `anchor_layer` still 17, `q-oncek` and `q-prefillk` get `k_layer` 18 with
`rank_layer` still 17, and `q-none` gets `from_layer` 18. The GLM conditions move by one layer in the same way. The thresholds do
not change.

**Cost.** About 80 job hours for the eight Qwen conditions, about 10 each, scaled from E025's estimate and not measured. With three
conditions at a time that is about 27 hours of wall time. The GLM conditions are not measured. This is above 24 GPU hours, so it needs
the human's approval before it runs. `q-dstpbudget` is not in `run_conditions`, so that it cannot block the others. Run it once
E025's `dstp` condition has finished: `./ck run E030 --gpus 0 --only q-dstpbudget`.

## Built and checked (2026-12-26, no real weights)

- The method is in `cuekeep/conditions/masking.py` (`VisionPulse`, `ImageOff`, FastV's rank layer), the per problem budget in
  `runner.py` (`keep_from_run`) and the verdicts in `cuekeep/eval/visionpulse_analysis.py`.
- The 150 problems are exactly the first 150 of E025's 300, checked with the loader's own selection.
- `./ck dryrun E030` passed on the laptop (14 conditions, CPU, tiny models, `q-dstpbudget` with a fixed ratio). In it,
  `q-stepk`, `q-oncek` and `q-prefillk` kept `q-vp10`'s number of tokens on every problem. The server smoke has not run.

## Runs

| Run dir | Date | Notes |
|---|---|---|
| | | |

## Results

## Gate decision
Not decided.
