# Impact review, 2026-12-25

Scope: README, results.md, the roadmap, decisions, E000 to E027, the draft `latex/cuekeep.tex`, and the simulated panel's report. The headline MathVerse and where/what numbers were recomputed from `runs/*/results.jsonl` (MathVerse with scorer version 3). The code was not audited line by line. New analyses below are exploratory and decide no gate.

## Verdict

The work is sound and not wasted. The current paper, "what pruning breaks in one thinking model", is mostly a careful confirmation of known results. One finding looks new: at a fixed visible budget, spending image tokens on the prompt and the opening of the trace beats spreading them evenly. Its explanation is not settled, and the baseline a reviewer will ask for first is missing.

A second finding is stronger than I first judged. A paper accepted at AAAI 2027 (2612.18988) concludes that grounding is "frozen at the prompt" and names reasoning-tuned models as untested. E013 and E026 already point the other way for two such models, on a different task. See the next section.

As it stands: a good workshop paper, borderline for Findings, not ready for a main track.

## The sharpest hook: is grounding frozen at the prompt in thinking models?

*Looking Without Seeing* (Ghazanfari et al., 2612.18988, 11 Dec 2026, read from its PDF) hides the image from generated tokens and leaves the prompt alone. That is the `img-0` / `img-f0` mask here.

| | Theirs | Here |
|---|---|---|
| Models | ten non-thinking VLMs, 2B to 32B | Qwen3-VL Thinking, 4B and 8B |
| Token cap | 768 | 8,192 |
| Cost of hiding the image from generation | a few points on multiple choice | 8B -34.7 [25.3, 44.0], 4B -45.8 [35, 57] |
| Share of the image's gain already secured by the prompt | 87 % pooled | about 29 % [0, 56] |

The 29 % is exploratory and rough: 43 multiple-choice problems, chosen because the first full trace finished, first scorer, gray image from E010 (34.9), hidden from the trace 51.2, full rerun 90.7.

Their limitations say that reinforcement-tuned reasoning models may behave differently. They did not evaluate pruning methods.

**What is not separated yet:** thinking training, trace length and task all differ between the two studies. The clean test crosses model (Instruct with a reasoning prompt, Thinking) with task (MathVerse, and one of their benchmarks such as MMStar), using full, `img-0` and gray, on Qwen3-VL and on GLM-4.1V. If the gap follows the thinking model, this is the paper, and the schedule is its consequence.

## What holds up

| Claim | Recomputed | Judgement |
|---|---|---|
| Schedule beats FastV at equal budget | E024 +14.0 (n = 100), E026 +9.3 (n = 150). Pooled +11.2 [5.6, 16.8], 41 gained and 13 lost | Strong. E026's problems are fresh |
| Schedule matches the full model on 8B | 64.0 against 63.3, full minus schedule -0.7 [-6.0, 4.7] | No loss detected. A 5-point loss is not excluded |
| FastV 33 % hurts long traces | 4B -27.7, 8B -16.0 | Strong, already known |
| The trace needs the image, not only the prompt | 8B full minus hidden +34.7 [25.3, 44.0] | Strong. Points the other way from 2612.18988, on a different task |
| FastV keeps TextVQA and loses RefCOCO | +0.5 and -27.0 | Solid, partly known |
| Hiding the image late costs little | -7.2 at T/4, p = 0.11 | Unresolved here, well supported elsewhere |

Per generated token the schedule uses less image than its control (0.380 against 0.418 on 4B, 0.394 against 0.458 on 8B), so budget accounting during decoding does not explain its win.

## What weakens it

1. **The prompt confound.** The schedule leaves the prompt unpruned and FastV prunes it. The budget counts generated steps only. The gain may come from the prompt. E025's `prompt-matched` arm decides this.
2. **Withdrawal is missing from E025.** Fewer Eyes (NeurIPS 2025 workshop) shows the whole image for M tokens and then removes it. On the 83 problems shared by E013 and E024:

   | Condition | Accuracy | Visible share |
   |---|---|---|
   | full, rerun | 75.9 | 1.000 |
   | schedule, 256 steps then FastV | 74.7 | 0.431 |
   | image removed after T/4 | 68.7 | 0.269 |
   | FastV at the schedule's budget | 57.8 | 0.418 |

   Removing the image after T/4 already beats matched FastV with a smaller budget: +10.8 [1.2, 20.5], p = 0.049. Schedule minus removal is +6.0 [-1.2, 14.5], p = 0.23. T/4 is a median of 558 steps, a longer opening than 256, so this is only a warning. Without a `withdraw256` arm nobody can tell whether the FastV phase does anything.
3. **MathVerse Vision Dominant is a poor place to argue for pruning.** The median image is 100 tokens in E026 and 117 in E024, so FastV 33 % keeps about 33 tokens. It removes about 5 % of the final cache entries in E026 and costs 16 points. The masks free no memory, and no speed or memory gain was measured. DSTP sets a minimum of 256 x 28^2 pixels, about 196 tokens for this model. The default here allows 64.
4. **E024 is not independent evidence.** 83 of its 100 problems are the ones on which E015's replay suggested the schedule. E026 is the clean test, but the schedule did not decide its gate.
5. **One model family.** 4B and 8B are both Qwen3-VL.
6. **DSTP.** The replay says it repairs 0.9 %. Its paper reports 40.28 to 58.49 for this same model in free generation. The signal layer is not stated there. Until E025 reproduces a gain or its absence, this is not a claim to publish.

## Leads to drop

- **"Pruning loss grows with the token cap" (decision 0018).** Mostly a floor effect, since few traces finish at small caps. As a share of the full model's accuracy the loss at 2k, 4k and 8k is 33, 27 and 37 % on 4B and 26, 22 and 25 % on 8B.
- **E027's long MathVerse part** (20 to 30 GPU-hours). LayerPos (2609.23715) and StandIn (2612.00844) already compare position schemes. Keep the short tasks if they are nearly free.
- **More where/what gates.** They support the paper but do not carry it.

## Nearest work

| Work | What it already shows | What is left here |
|---|---|---|
| TVC, 2503.13360, ACL 2025 | QVQ-72B loses about 2 points when the image goes at the midpoint, about 20 when it goes early | Finer onsets, rerun baseline |
| Fewer Eyes, NeurIPS 2025 workshop | Kimi-VL Thinking on MathVerse: 70.27 full, 67.61 with withdrawal after 500 tokens | Equal-budget comparison with pruning |
| Sammani et al., 2606.28864, ECCV 2026. **Not in the notes** | Dropping the image after about 200 steps costs almost nothing | Thinking models, long traces |
| Sammani and Deligiannis, 2611.28684 | The same over eight models, by time and by layer. v3 (21 Dec) checked in its PDF: 2,048-token cap, no thinking variant named, no FastV, no partial pruning, no MathVerse | Thinking models, equal-budget pruning, time and layer crossed. The note covers v1 |
| Ghazanfari et al., 2612.18988, AAAI 2027. **Not in the notes** | 87 % of the image's gain is secured at the prompt in non-thinking VLMs | Thinking models, which point the other way here. See above |
| Osaka et al., 2607.12815. **Not in the notes** | Masks answer-to-image attention by layer and token. The need fades once the text states the attributes | Natural long traces. No pruning there |
| DSTP, 2604.12358 | Static pruning fails on visual reasoning, re-admission helps | An equal-budget test |
| VisionPulse, 2605.31457, ICML 2026 | Same 4B Thinking model, at most 10 % of tokens per step at no average loss. No MathVerse | It must be a baseline or be discussed |
| ViMoD, 2610.12060 | Learned recall, full prefill, 53 to 54 on MathVerse at 30 to 40 % | A training-free schedule |
| SCOPD, 2609.34044. **Not in the notes** | Under pruning much evidence is still there but not used | Another explanation to discuss |
| FEATHER, 2412.13180, ICCV 2025 | FastV collapses on RefCOCO | TextVQA survives here |
| Liao et al., 2510.07143, ACL 2026 | Downsampling beats many compression methods | Confirms E019 |

No paper found compares ways of spending one visible budget over generation time. That is the opening. The search was about 20 web calls plus one arXiv query for recent work (the newest 120 of 225 hits, titles read, closest papers opened), so it is not proof.

## Next steps, in order

1. **E021 is in (same day).** Removing the whole image at a median of 223 steps scores 57.8 against 75.9 for the full rerun. Near step 256 (70 problems, median 250) removal scores 64.3 and the schedule 75.7: +11.4 [2.9, 21.4]. So the FastV phase after step 256 appears to matter. Exploratory, on dev problems, with runs from different days. `withdraw256` is still needed, but as a confirmation.
2. **Finish E025.** Read `sched256` against `prompt-matched` first.
3. **Add `withdraw256`** (image hidden from step 256) on E025's problems. About 20 job-hours, from E025's own estimate. Register it before looking.
4. **Run the prompt-or-trace cross** described above. It is inference only and needs no new method.
5. **Repeat the core arms where images are large.** MathVerse Vision Only is already loaded: median 788 image tokens, 29 % of the final cache.
6. **Repeat on GLM-4.1V-9B-Thinking.** The adapter exists.

Core arms: full, FastV matched, prompt-matched, withdraw256, sched256.

## How to read the outcomes

| E025 and withdrawal | Paper |
|---|---|
| Schedule beats prompt-matched and withdrawal | "When a visual budget is spent matters as much as its size." Main-track shape once steps 5 and 6 hold |
| Schedule equals prompt-matched | "Static pruning fails because it prunes the prompt." Simple, useful, and it changes how pruners are compared |
| Schedule equals withdrawal | Fewer Eyes is confirmed at equal budget. Workshop |
| Schedule does not beat matched FastV | The diagnosis paper. Workshop or Findings |

## Fixes to the draft

- Add E026, and remove "one model" where it no longer holds.
- Cite 2612.18988 and state the disagreement in the introduction.
- Cite 2606.28864, 2607.12815 and 2609.34044. Narrow the claim about crossing onset with layer.
- Cite TVC for its image-removal test, not only for attention.
- State image token counts beside every MathVerse pruning number.
- Rescore E010 before quoting it.
