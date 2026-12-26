# E029: VisionPulse reimplementation check on ChartQA

- **Created:** 2026-12-26 · **Status:** ☐ pre-registered and built, not run · **Gate:** G29 · **Unlocks:** E030
- **Design:** the agent's, after the human asked for a newer pruning baseline than FastV (2026-12-26). The thresholds are the
  agent's proposals, made before any run, for the human to review.
- **Provenance:** [provenance.yaml](provenance.yaml) · **Config:** [config.gate.yaml](config.gate.yaml)

## Pre-registration (written 2026-12-26, before any run)

**Why.** The draft compares only with FastV (2024). VisionPulse (Xu et al., ICML 2026, arXiv 2605.31457) is a recent pruning method
for thinking models. It chooses the image tokens again at every decode step. Its authors released no code, so this is our
reimplementation from the paper. Before E030 draws conclusions with it, it has to reproduce the paper's result on one of the
paper's own benchmarks. ChartQA is one of them, its score is a rule and not a judge model, and the paper reports that VisionPulse
keeps the full model's accuracy there.

**Question.** Does our VisionPulse keep Qwen3-VL-4B-Thinking's accuracy on ChartQA at 10 % and 5 % of the image tokens per step, as the
paper reports, on a benchmark where taking the image away from the same layers does cost accuracy?

**The method, as in the paper.**
- At every decode step, the current token's attention at the anchor layer l_a = 17 scores each image token by its probability,
  averaged over heads (equation 2).
- A softmax of the same logits at temperature tau, summed over the image tokens and taken as the maximum over heads, gives the visual
  mass (equations 5 to 7). The number of kept tokens is that mass times N_v, clamped to 0.05 to 0.10 of N_v with tau 0.4 (the 10 %
  setting) or to 0.01 to 0.05 with tau 0.1 (the 5 % setting).
- The kept tokens are the ones with the top scores. From layer l_a on, the step attends to them only, among the image tokens.
- The prompt sees the whole image.
- The FastV baseline scores the image with the last prompt token's attention at layer 17 and prunes from layer 17, following the
  paper's "la = 17" and its statement that VisionPulse prunes "at the same layer".
- Sampling at temperature 0.7, at most 16,384 tokens (Appendix B.1), with VLMEvalKit's ChartQA prompt and score.

**Choices the paper leaves open** (the full list is decisions/0019).
1. l_a = 17 is read as a layer counted from 0. GLM-4.1V (40 layers) uses 19, the same relative depth.
2. Masking starts at l_a itself.
3. Tokens are ranked by the plain attention probability. The temperature is used for the budget only.
4. The budget is rounded to a whole number of tokens, at least 1.
5. The paper does not state top_p or top_k. Each model keeps its own: 0.95 and 20 for Qwen, 0.6 and 2 for GLM, whose
   sampling is therefore close to greedy.
6. The dropped tokens are masked, not removed, so nothing is said about speed or memory.

**Sample.** 100 questions drawn with seed 0 from all 2,500 ChartQA test questions (written by people and by machine, as the
evaluation kit uses them). Every condition runs the same questions in the same order, with the same random seed for each question.

**Conditions.**

| Condition | What it is |
|---|---|
| `q-full` | Qwen3-VL-4B-Thinking with the whole image |
| `q-vp10`, `q-vp5` | VisionPulse, the 10 % and the 5 % setting |
| `q-none` | No image from layer 17 on, from decode step 1. The prompt sees the whole image |
| `q-fastv10`, `q-fastv5` | FastV keeping 10 % or 5 %. Reported, not deciding |
| `g-full`, `g-vp10`, `g-none`, `g-fastv10` | GLM-4.1V-9B-Thinking, the second model family. Reported, not deciding |

**Measure.** VLMEvalKit's relaxed accuracy on the whole text after `</think>` (row field `vlmeval_correct`). A trace that never closes
its thinking has no answer and counts as wrong. GLM rows are the exception: there the content of GLM's answer box is matched,
when it gives one. The repo's own ChartQA score is reported beside it.

**Pass criteria (G29), decided on Qwen.**

| | Criterion | The paper's value |
|---|---|---|
| c1 | `q-full` minus `q-vp10` is at most 8 points | 0.4 |
| c2 | `q-full` minus `q-vp5` is at most 10 points | 2.0 |
| c3 | `q-full` minus `q-none` is at least 20 points | not reported |
| | `q-full`, `q-vp10`, `q-vp5` and `q-none` finished all 100 questions, and every pruned arm was really pruned | |

G29 passes if all of these hold. The verdict is `replicates`, else `does_not_replicate` when c1 or c2 fails, else `uninformative`
when only c3 fails, and `incomplete` when an arm is unfinished or was not pruned as registered. For `q-vp10`, `q-vp5`
and `q-none` that means one first pruned layer and one number of masked layers at every decode step of every question.

Why these margins. With 100 questions, the difference of two conditions has a standard error of about 3 to 4 points if they
disagree on 10 to 15 % of the questions (not measured here), and sampling adds noise of its own. So c1 and c2 allow about two
standard errors beyond the paper's loss. c3 is two and a half times the margin of c1. Without it, a benchmark that hardly needs the
image during decoding would pass any selection.

Why FastV does not decide. The paper's FastV falls to 16.3 and 12.9 on ChartQA. Ours masks attention and keeps every token in the
cache, and it may not fall as far (from layer 2, keeping 25 %, it still scored 42 in E018). Requiring that fall would test the
baseline, not our VisionPulse. FastV is run and shown beside the paper's values. An earlier draft of this plan, never run, required
both VisionPulse settings to be 30 points above FastV.

**On fail.** `uninformative` goes to the human. For `does_not_replicate` there is one rescue, fixed now, for the reading that
pruning starts one layer after the anchor. VisionPulse then prunes from layer 18 with the anchor still 17, the no image arm starts
at layer 18, and FastV prunes from layer 18 with its ranking still at 17:

```bash
./ck run E029 --gpus 0 --only q-vp10 q-vp5 q-none q-fastv10 q-fastv5 --fresh q-vp10 q-vp5 q-none q-fastv10 q-fastv5 \
  --set conditions.q-vp10.start_layer=18 --set conditions.q-vp5.start_layer=18 --set conditions.q-none.from_layer=18 \
  --set conditions.q-fastv10.k_layer=18 --set conditions.q-fastv5.k_layer=18
```

If it fails again, the human decides. E030 stays held.

**Reported, not deciding.** Each condition's accuracy and mean trace length beside the paper's Table 1, the share of traces that reach
the cap, the mean share of image tokens VisionPulse kept per step (`vp_share`), the mean visual mass (`vp_mass_mean`, in each row), and the
GLM conditions. The
paper has no GLM numbers.

**Limits.**
- 100 sampled questions, not all 2,500.
- One sampled run per condition. A rerun with another seed would change some answers.
- The paper's judged benchmarks are not reproduced.
- Passing G29 means our reimplementation behaves like the paper's method on this benchmark, not that the two are identical.

**Cost.** About 12 job hours for the 10 conditions, a rough estimate that nothing has measured. The smoke shows the time per question.

## Built and checked (2026-12-26, no real weights)

- The method is in `cuekeep/conditions/masking.py` (`VisionPulse`, `ImageOff`, FastV's rank layer), the conditions in `run.py`
  and the config, and the verdict in `cuekeep/eval/visionpulse_analysis.py`.
- `./ck dryrun E029` passed on the laptop (10 conditions, CPU, tiny Qwen3-VL and tiny GLM-4.1V). The tiny traces are 16 tokens
  long, so long traces are not tested. The server smoke has not run.

## Runs

| Run dir | Date | Notes |
|---|---|---|
| | | |

## Results

## Gate decision
Not decided.
