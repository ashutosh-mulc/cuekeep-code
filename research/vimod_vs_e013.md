# Why E013 and ViMoD seem to disagree, and the check (2026-12-22)

From the human's to-do list (2026-12-22 walkthrough). ViMoD (Xue et al., arXiv 2610.12060; note:
[xue2026vimod](literature/papers/xue2026vimod.md)) gains on MathVerse with Qwen3-VL-4B by looking back at the image
during reasoning. E013 finds the image barely matters after the first quarter of a trace. Why?

## What each one measures

| | E013 (G14) | ViMoD |
|---|---|---|
| Model | Qwen3-VL-4B-**Thinking**, greedy, 8,192 cap | Qwen3-VL-4B-**Instruct**, explicit CoT prompt, greedy |
| Traces | median 2,356 tokens (Vision Dominant) | not reported; outputs limited per task (MMMU-Pro 4,096) |
| Prefill | full image | full image |
| Decoding view before the change | **the full image** until step t | **Coarse summary from step 0** (11–25 % nominal) plus recalled Fine groups |
| The change | the whole image hidden from t = f·T on | Fine recall on vs off, or repeated vs one recall |
| Items | 83 Vision Dominant problems, MathVerse dev | MathVerse (split not named in Table 1; diagnostics on testmini) |
| Noise | the unmasked rerun changes 13.3 % of answers | single greedy runs; no CIs or seeds reported |

## The two readings are compatible

1. **E013 agrees that the decoder needs the image from the first generated token.** Hiding the whole image from step
   0 changes 65 % of answers and drops accuracy from 56.6 to 28.9 %. FastV at a third changes 43 %. ViMoD's "without
   Fine recall" (Coarse only from step 0) costs 5.9 points on DynaMath and 12.8 on MMMU-Pro. Both say a degraded view
   from the start is costly.
2. **ViMoD never beats the full model on MathVerse.** Its best is 54.01 against Full's 58.60 (Table 1). Its gain is
   over one-shot pruning at the same average budget. That is recovery of what pruning lost, and E013 does not
   contradict it.
3. **The only late-look evidence is under a degraded view, and not on MathVerse.** Repeated recall beats a single
   recall by 3.35 points (DynaMath) and 8.12 (MMMU-Pro) (Table 3). That is the to-do's **reason 1**: a decoder that
   only ever saw a Coarse summary has to fetch detail again as its reasoning moves between regions. A decoder that
   read the full image during the first quarter may already carry what it needs in its text.
4. **Reason 2 (noise) also holds.** At n = 83 with a 13 % rerun floor, E013 cannot resolve differences below about
   10 points (G14's CIs are ±7–10 points). A late effect the size of ViMoD's DynaMath gain (3.35) would be
   invisible. E015's teacher forcing measures the full-image case without rerun noise.
5. **Smaller differences.** A thinking model writes much longer traces than an Instruct model with a CoT prompt,
   so "a quarter of the trace" means about 560 tokens in E013 (the median step at which f = 0.25 hides the image). The MathVerse splits also differ.

The to-do's two reasons are both plausible, and nothing in ViMoD's paper tells them apart. The cheapest test of
reason 1 is the human's check below.

## The check (human's design): E013's cutoffs with pruning from the start

- **What.** Rerun E013's cutoffs, but decode from a pruned view: FastV keep 1/3 from layer 2, as G11 ran it. At step
  t = f·T (f = 0, 0.25, 0.5, 0.75), hide the rest of the image too.
- **Reading.** If late cutoffs change more answers under pruning than under the full image (each above its own
  rerun noise), late looks matter when the first look was degraded: reason 1. If not, ViMoD's late recall gains are
  either too small for this test or specific to its Instruct setup.
- **Built as:** [E022](../experiments/E022-pruned-view-cutoff-timing/) (gate G23). The pre-registration states the
  power plainly: on the 67 problems where G11's full and FastV runs both finished, FastV's own rerun changes 17.9 %
  of its answers. The test can only see differences of about 20 points.
- **A noise-free complement**, if G23 cannot decide: E015's teacher-forced passes over E013's `fastv33` traces,
  with FastV's kept set hidden from t. That would compare the same-steps KL ratio with E015's full-image map. Not
  built (the human decides).
