# Making the case stronger: what to run, and what each result decides

**Status, 2026-12-26: step 1 is approved by the human and registered (E025's Amendment 3 and E031). Everything after step 1 is a
proposal: not approved, not built.** This file is not a pre-registration. The experiments' own READMEs are.

**Read on 2026-12-28:** E025's D1 is `not_separated`. By the tables below that means E034 and E030 next, not E033. E031
(D2, D3) is unchanged.

**Checked on 2026-12-30, at the human's request: do E033 and E034 still ask something that is open?** Neither is registered or built.

| | Its question | Is it still open? | Outcome |
|---|---|---|---|
| E033 | Why is the opening special? | Its premise was not shown. It runs only if D1 says `opening`, and D1 is `not_separated`. That the image matters most early is also published (2611.28684, 2606.28864) | **closed** by its own rule |
| E034 | Does the schedule hold on GLM and on large images? | Not answered as such, but no answer would change what we do: E031 did not show the schedule to beat a smaller image, so there is no method to generalise. About 290 job-hours | **not to be built** unless the human asks for it |

What stays ours from this line: with a **thinking** model on MathVerse, dropping the image after 256 tokens still costs 5.3 points [1.3, 9.3] (E031, Qwen). 2606.28864 reports
"almost no effect" after about 200 steps, for prompted models that are not thinking models and at most 1,024 tokens. GLM's difference in E031 is +3.0 [−3.0, 10.0], not shown.

## The claim under test

> In a thinking VLM the image matters most at the start of the reasoning. At one budget, keep it whole for the prompt and the
> first 256 generated tokens, and spend little afterwards.

- **What we have.** This schedule beats even pruning by 14 points (E024, 4B, 100 dev problems) and by 9 (E026, 8B, 150).
- **What is missing.** The unpruned prompt may explain the gain. One model family. One benchmark, with small images (median
  121 tokens on E025's problems). No trivial baseline.
- **What a literature check changed.** Budgets that change over decoding are already published (ST3, arXiv 2412.20105;
  DyRate, 2501.14204; full view then drop, 2611.28684). So the idea of a time-varying budget is not ours to claim. An
  equal-budget test on a thinking model, and why it works, can be. (A subagent read these. Check them before citing.)

## One rule for every decision

A difference is **shown** when its 95 % CI is above 0 and exact McNemar p < 0.05 (E025's rule). Anything else is **not shown**,
and is never read as "no difference". At 300 problems the standard error is about 2.6 points, so true gaps under about 7 points
will often not be shown.

## Step 1: two runs decide which paper this is

### D1: opening or prompt? (E025)

Three comparisons: **A** = schedule minus FastV matched, **B** = schedule minus prompt-matched, **C** = prompt-matched minus FastV
matched. Read the first line that applies.

| If | The finding is | Then run |
|---|---|---|
| A and B shown | the opening | E033, E034, E030 |
| else C shown | the prompt: prune the generation, not the prompt | E034, E030 |
| else A shown | prompt and opening together, not separated | E034, E030 |
| else | no schedule effect shown. The paper is the diagnosis | E030's VisionPulse against full only |

C and this table are registered by [E025's Amendment 3](../experiments/E025-protect-the-opening-main/README.md), written after
E025 had started and before any of its results reached the repository.

Also reported, decides nothing: A by thirds of the **full** run's trace length. A schedule's short traces see more of the image
than its constant control, long ones see less.

### D2 and D3: two cheaper alternatives ([E031](../experiments/E031-what-the-schedule-needs-after-the-opening/README.md))

| Condition | What it is | Code |
|---|---|---|
| `drop256` | whole image for the prompt and 256 tokens, then none | exists (`region_mask`, `from_step: 256`) |
| `small` | the image downsized to the schedule's realised share | small: take the ratio from a run |

4B on E025's 300 problems decides. GLM on 100 dev problems is reported, with its own schedule run as the reference (D6
reuses that run).

- **D2, is any image needed after the opening?** Schedule over `drop256` shown: yes, keep the third. `drop256` over schedule
  shown: drop it. Neither: claim neither, report the interval, keep the third.
- **D3, is a smaller image just as good?** Compare `small` with the method D1 points to (the schedule, or prompt-matched when D1
  says prompt). Method over `small` shown: we may propose it. Otherwise: no method claim, `small` is reported beside it. `small`
  over the method shown: recommend resizing. D3 compares methods. The claim about timing rests on D1 alone. A label also needs a
  fair budget: `small` must not have had less of the image than the method when it loses, nor more when it wins (within 0.01).

## Step 2: the experiments D1 releases

### D4 and D5: why the opening? (E033, only if D1 says opening)

A cheap replay on Kaggle, [E032](../experiments/E032-prompt-or-opening-replay/README.md), looks at the same questions first. It is
exploratory and decides nothing, but it can say which of these conditions is worth server time.

| Condition | What it is | Code |
|---|---|---|
| `late256` | prompt whole, third, **whole again for tokens 256 to 511**, third. Budget 0.417 against the schedule's 0.419 (E024 lengths), 0.450 against 0.459 (E026) | small: a full view window |
| `third` | prompt whole, third from the first token | exists |
| `copied` | as `third`, but the first 256 tokens are copied from the schedule's trace | moderate: a forced prefix |

- **D4.** Schedule over `late256` shown: the first 256 tokens do more than the next 256. `late256` over schedule shown: the
  next window does more, rethink. Neither: claim nothing beyond D1. No condition tests a window late in the trace.
- **D5.** `copied` over `third` shown (same budget, only the words differ): the words written in the opening carry a gain.
  Schedule over `copied` shown (same words, only the view differs): seeing during the opening matters beyond its words. Claim
  each only if shown.

### D6 and D7: does it travel? (E034)

The **headline comparison** is B when D1 says opening, C when it says prompt, A when not separated. A screen on a small sample
only decides whether to spend the confirmation run. Only the confirmation supports a claim.

| | D6: second family | D7: second benchmark with large images |
|---|---|---|
| Model and data | GLM-4.1V, MathVerse | 4B, MMMU-Pro standard (10 options), one image of 400 tokens or more (501 of 1,730). GLM on 100 items, reported |
| Screen conditions | full, FastV, schedule, FastV matched, prompt-matched | the same and a gray image |
| Confirm conditions | full, schedule, FastV matched, prompt-matched | the same |
| Fit check | median trace over 1,000 tokens | median trace over 1,000 tokens, and gray costs 10 points or more |
| Screen | 100 dev problems: full minus FastV at least 5 points **and** headline at least +3 | 150 items: headline at least +3 |
| Confirm | E025's 300 problems (new to GLM): headline shown | 300 further items: headline shown |
| Passes | "two model families" | "a second benchmark, large images too" |
| Fails | the paper says Qwen3-VL | the paper says MathVerse with small images. Size and benchmark stay unseparated |

The screen passes a true zero about a quarter of the time, which is why it proves nothing by itself.

D7 needs building first: an MMMU-Pro loader, and a scorer for letters up to J that leaves every MathVerse verdict as it is.
Our scorer stops at H, and 95 of the 501 items have the answer I or J.

### D8: does it help a per-step selector too? (E030, two conditions added)

Both conditions choose tokens at every step and keep a fixed count for each item. `vp-open` shows the whole image for 256
tokens and then keeps `q-vp10`'s count. `vp-even` keeps one count throughout, set to `vp-open`'s visible share over all
steps. Shown (`vp-open` over `vp-even`): the schedule helps a second selector. Not shown: claim
nothing about per-step selectors. E030's registered questions are unchanged. No E030 run exists, so it can be amended.

## What we would submit

| D1 | D3 | D6 and D7 | Paper | My judgement of its reach |
|---|---|---|---|---|
| opening | method shown | both pass | "When to spend the image budget", with D5's reason if it shows one | main track |
| opening | not shown | both pass | where and why pruning hurts, no method claim | main track if D5 shows something, else Findings |
| opening | either | at least one fails | the same, with its scope stated | Findings |
| prompt | either | both pass | "Pruning results mix two budgets, prompt and generation" | main track if E030's Q3 (the same from layer 17) shows it too, else Findings |
| prompt | either | at least one fails | the same, with its scope stated | Findings |
| not separated | either | any | keep prompt and opening whole, cause open | Findings or workshop |
| no effect shown | none | none | what pruning breaks in thinking models | workshop or Findings |

## Order and cost

Estimates scale E025's figure, about 20 job-hours for one 4B condition on 300 problems. GLM and MMMU-Pro are not measured.

| Step | What | Job-hours | Waits for |
|---|---|---|---|
| 0 | Amend E025 (comparison C), build and register E031 | laptop only | your approval, and no E025 output read yet |
| 1 | E025 and E031, with E031's GLM arms | about 180 | step 0 |
| 2a | E034 screens | about 130 | D7's loader and scorer. Read after D1 |
| 2b | E029, then E030 with the two added conditions and its GLM arms | about 200 | the two conditions built, E029 passing |
| 2c | E033 | about 80 | D1 = opening |
| 3 | E034 confirmations | about 160 | its screen passing |

Step 1 is about two and a half days of one card at three jobs, and it decides how much of the rest runs. Everything together
is about 750 job-hours, roughly 10 days of one card. Each step needs your approval (over 24 GPU-hours).

## For you to decide

- **A measured saving.** The masks free no memory, so we claim none. If the paper proposes the schedule as a method, a reviewer
  will ask for a real saving. That means evicting image keys after token 256, which reopens what decision 0009 dropped.
- **Two families.** E031 and E033 carry GLM arms on 100 dev problems, reported only, to keep the project rule. About 40
  job-hours. You may waive them.

## Left out, on purpose

- A sweep of the opening length. It draws a curve and changes no decision here.
- A random third after the opening. No claim above needs it.
- KV eviction methods (for example ViFlow-KV, 2612.33367). They save memory, which we do not claim. Cite them.
- E027 (position IDs) and more where/what tasks. Neither moves the main claim.
- E028 stays registered and runs when a card is free. It shapes the introduction, not these decisions.
