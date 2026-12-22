---
citekey: xue2026vimod
title: "Look Back, Think Ahead: Visual Memory on Demand for Efficient Multimodal Reasoning"
authors: "Xue, Yicheng; Wu, Han; Yang, Jufeng; Dong, Minjing; Chen, Xinghao; Chen, Hanting; Guo, Jianyuan"
year: 2026
venue: "arXiv preprint (v1, 8 Oct 2026), no venue stated"
arxiv: "2610.12060"
doi: ""
tags: [visual-tokens, decode-time-recall, token-pruning, qwen3-vl, closest-work]
read_status: skimmed
code: "none stated in v1 (checked 2026-12-22)"
---

# ViMoD: Look Back, Think Ahead

**One-line:** a frozen Qwen3-VL-4B-Instruct decodes from a small learned "Coarse" summary of the image. A learned
router re-admits groups of the original "Fine" visual tokens every 16 generated tokens. At matched average
visual budgets it beats one-shot pruning (FastV, VisionZip, DivPrune) and a DSTP adaptation.

Read 2026-12-22 from the arXiv v1 PDF (text extracted; Sec. 3.1, 4.1–4.3, 5, App. C.1, C.5 and Tables 1 and 3
read in full). Quotes below are verbatim.

## Mechanism
- **Prefill is full.** "ViMoD performs prefill using a multimodal backbone with frozen parameters θFrozen and
  retains the original visual and text key–value (KV) banks" (Sec. 3.1). So the prompt's text tokens read the whole
  image, as in our E013.
- **Decoding is degraded from the first generated token.** "All Coarse entries remain active. Unselected Fine
  entries remain stored for later access but do not participate in attention" (Sec. 3.1). The 9:1 and 4:1 memories
  keep "nominal Coarse fractions of 11.1% and 25%" (Sec. 4.1). Target budgets of 20, 30 and 40 % count Coarse plus
  active Fine tokens per decode pass.
- **Recall.** TRACE, a small state-space router, decides HOLD or UPDATE "at fixed token intervals" (every 16
  generated tokens, App. table). Recall uses the original Fine KV. DART (grouping) and TRACE are trained: DART with
  distillation from the full model, TRACE with supervised annotations from a larger model, then RL (RLOO).
- **Model and decoding.** "We use a frozen Qwen3-VL-4B-Instruct" (Sec. 4.1); not a thinking model. MathVerse uses
  an explicit CoT prompt (‡ in Table 1). Greedy decoding; output limits "vary across tasks" (App. C.1); MMMU-Pro
  uses 4,096 tokens. Peak memory is higher than Full's: "42.67 GiB (Full: 38.40 GiB)" (Sec. 4.4).

## Results that matter to us
- **MathVerse, Table 1** (the split is not named in the table; the cost diagnostic uses 300 testmini items):
  - Full: 58.60.
  - ViMoD: 50.25 (20 %, 9:1); 53.12 / 53.55 (30 %, 9:1 / 4:1); 54.01 / 53.86 (40 %).
  - FastV: 37.31 / 41.95 / 46.27. DivPrune: 41.75 / 46.42 / 50.51. DSTP† (their adaptation on DART memory): 49.21
    (20 %); 51.22 / 52.94 (30 %); 52.01 / 53.71 (40 %).
  - **ViMoD stays below Full at every budget.** Its gains on MathVerse are over pruning baselines, not over the full
    model.
- **The recall ablation is not on MathVerse** (Table 3, 9:1, 30 %; DynaMath / MMMU-Pro):
  - ViMoD: 53.65 / 25.03;
  - without Fine recall: 47.72 / 12.20;
  - with a single recall: 50.30 / 16.91.
  - "Relative to single recall, it improves DynaMath and MMMU-Pro by 3.35 and 8.12 percentage points" (Sec. 4.3).
    How the single recall is placed is not defined in the text read.
- **Why stage-wise access** (Figs. 1–2, diagnostics on full-context Instruct responses): attribution maps change
  between 16 windows of a response. On MathVerse at 50 % retention, larger changes go with lower answer retention
  under one-shot compression (Fig. 2a). On MMMU-Pro, giving annotated regions stage by stage needs about 23.9 % of
  the tokens to reach 70 % of Full's accuracy, against 36.0 % for their union given at the start (Fig. 2b).
- **Longer traces under pruning.** "For FastV on MathVerse, longer responses at several retention ratios offset
  the reduction in FLOPs per generated token" (Sec. 1, Fig. 3). Our G11 saw the same.

## Overlap with CueKeep / how we differ
- **Their look-back always repairs a degraded view.** Every ViMoD comparison keeps decoding on Coarse context
  from step 0. "Without Fine recall" is that view alone. None of them hides a full view part-way through, as E013
  does. So they show that a decoder working from a degraded image gains from looking back. They do not show that
  a decoder that saw the full image needs it again late. Our comparison is in
  [research/vimod_vs_e013.md](../../vimod_vs_e013.md).
- **Instruct with a CoT prompt, not a thinking model.** E013's traces are Qwen3-VL-4B-Thinking's (median 2,356
  tokens).
- **Learned and memory-hungry.** Training-free selection (FastV, DivPrune, DSTP) is what we study. ViMoD keeps all
  visual KV, so it saves compute, not memory.

## Baseline implications
- No code. A faithful reimplementation would need their DART and TRACE training data and recipe (App. B).
- Their DSTP† is not DSTP: it runs DSTP's attention-change rule on ViMoD's DART memory.
- The budget accounting counts Coarse plus active Fine tokens per decode pass, averaged within an example. That is
  close to our `visible_visual_frac`.
