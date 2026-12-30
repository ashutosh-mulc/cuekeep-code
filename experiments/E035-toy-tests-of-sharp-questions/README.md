# E035: Toy tests of sharp questions

- **Created:** 2026-12-29 · **Provenance:** [provenance.yaml](provenance.yaml) · **No gate.** Laptop only, no real model weights.
- **Why.** The human asked for sharp questions with exact answers, each tested on a toy case with known truth, using tools from other
  fields. Predict first, then run. A question that fails is killed and the reason is kept. The idea is then changed, not its wording.

## Pre-registration, round 1 (written before any toy code existed)

**The toy.** An image is a row of N cells. Cell i shows a value f(i), where f is one random cycle through all N values, so no answer can be guessed
from the question (chance is about 1/N). A small transformer reads the image, then a question, then writes its answers one token at a time.
*Hidden* means what it means in our real runs: the generated tokens cannot attend to the image, the prompt still can.
- **Parallel** question: q1 to q8. The trace writes f(q1) to f(q8). Eight facts, all known in advance.
- **Serial** question: s. The trace writes f(s), f(f(s)), and so on, eight times. Also eight facts, but each look-up needs the answer before it.
Both have the same image, prompt length, trace length and number of facts. N = 32, 4 layers, 4 heads, width 128, three seeds. Accuracy is read at
answer j while the model writes freely. Checking that the model with full access learns the task is debugging, not a result.

| | Question | Borrowed tool | Belief it would break | Prediction | Killed if |
|---|---|---|---|---|---|
| T1 | When attention to the image falls during a long trace, does the model look less, or is the same look divided among more tokens? | Economics: nominal against real value, with a deflator | "Models forget the image as they reason" (visual forgetting) | Trace of 48 steps, each needing exactly one look-up. Mean image attention falls by 20 % or more from the first to the last quarter at 99 % accuracy or more. The deflated value (odds of image attention times the number of text tokens per image token) stays within 20 % | attention does not fall, or the deflated value moves more than 20 % |
| T2 | Does hiding the image measure what the model needs, or what it is used to? | Neuroscience: a sudden lesion against a brain that grew up without the part | "The cost of an attention knockout shows what is necessary" | Parallel task, answers 2 to 8. A model trained with access loses 50 points or more when the image is hidden. A model trained with it hidden loses 2 or less against full access | sudden cost under 20 points, or the trained one loses over 10 |
| T3 | Is it the number of facts or the order they depend on each other that makes the image necessary later? | Communication complexity: pointer chasing, rounds against bits | "More visual facts need more looking back". This was my own proposal earlier today | Models trained with the image hidden. Parallel: 95 % or more at answer 8. Serial: 90 % or more at answer 1, 40 % or less at answer 8. With the image visible both are at 99 % or more | parallel under 80 % at answer 8, or serial over 80 % |
| T4 | Is "grounding is frozen at the prompt" a fact about the model, or about how many text tokens follow the image? | Coding theory: channel capacity | "The prompt secures the image, or it does not, and that is a property of the model" | Serial task trained hidden, with m empty tokens after the image. m = 0 fails as in T3. m = 32 (one per cell) brings answer 8 to 90 % or more | m = 32 gains under 20 points |
| T5 | Are the boxes that go wrong after renumbering lost, or written in other coordinates? | Geodesy: a datum shift | "Renumbering destroys location information" | E027, Qwen Thinking, `grid`. Undoing the known packing on the output box, with no fitting and no model, wins back 10 or more of the 31 lost points | under 5 points |
| T6 | Can a better token scorer rescue pruning that is done once, before the answer starts? | Query complexity: adaptive against fixed queries | "Pruning fails because the wrong tokens are kept" | Keep 8 of 32 cells with a perfect scorer that knows the question. Parallel stays at 95 % or more. Serial at answer j follows the product of (8 − i) / (32 − i) for i = 1 to j − 1, within 5 points. One cell chosen anew at each step gives 95 % or more | serial is over 20 points above the formula at any answer |

**Is it obvious or known?** My view before looking further: T1 is simple arithmetic if true, but the field reports the fall as forgetting. T2 is known as "remove
and retrain" for image classifiers. T3 has theory for text (pointer chasing in transformers). T5 is a small question. T6 follows from T3 if T3 holds.
The literature is checked only for questions that survive.

### Changes before any result (2026-12-29, only full-access learning had been looked at)

- N = 32 with width 128 did not learn both tasks in a few minutes, even with the image visible. The toy is now N = 16, width 64, one network
  trained on both tasks at once. With the image visible it reaches 100 % on both. No hidden, pruned or attention result had been seen.
- T4 follows: m = 16, still one empty token per cell. T6 follows: keep 4 of 16 cells (25 %). The formula is then the product of (4 − i) / (16 − i)
  for i = 1 to j − 1, plus a guess of 1 in 15 when a needed cell is gone. All thresholds stay.
- T1 uses N = 32, a prompt of two tokens and 24 look-ups, so that no value repeats and the text grows thirteenfold.

## Round 1 results (2026-12-29)

Files: `results/round1/`. Accuracy in %, answer 1 to answer 8. Chance is about 7.

| | Predicted | Found | Verdict |
|---|---|---|---|
| T1 | attention falls 20 % or more, deflated value flat | falls from 0.90 to 0.72 or so, but the deflated value **rises by more than half**. Accuracy fell as low as 58 % late in the trace, so the toy also missed its own requirement | **killed** |
| T2 | sudden cost 50 or more, trained cost 2 or less | sudden: 100 to 7. Trained hidden: parallel 100 in one seed, stuck near 9 in two. Serial 100 in all three | **killed as registered** (two seeds), the question stays open |
| T3 | parallel survives, serial collapses | **the reverse**: serial 100 at every answer in all three seeds | **killed** |
| T4 | needs 16 extra tokens | nothing to gain, serial was already 100 without them | **killed** |
| T5 | unpacking wins back 10 or more of 31 points | right boxes **fall from 31 to 9**. The same unpacking takes a made up reader of packed ids from 0 to 98, so the method works | **killed** |
| T6 | the right cells kept: parallel 95 or more | **0 %, with the needed cell in view**. Even one cell per step, always the right one, gives 0 to 11 | **killed** |

**Why they failed.**
- **T3, T4:** eight question tokens can carry the whole image (16 cells of 4 bits). Then the order of the look-ups does not matter. I had thought of the
  prompt as computing the answer. It copies the picture instead.
- **T1:** trained look-ups are sharp, so more text hardly dilutes them. Dividing by the text length over-corrects.
- **T5:** the boxes are not in other coordinates.
- **T6:** 0 % is below chance, so the model is not guessing. Each value occurs once in the image. I suspect that it answers with the value it does *not* see.
  Answers whose cell was dropped are right 8 to 11 % of the time, near 1 in 12, the number of values missing from the four kept cells.

## Pre-registration, round 2 (written after round 1, before any round 2 code ran)

The image is changed so that nothing can be found by elimination: values are drawn at random, except along the path of the serial question, which
never repeats. Both tasks use the same kind of image. Chance is about 6 %.

| | Question (changed idea) | Borrowed tool | Belief it would break | Prediction | Killed if |
|---|---|---|---|---|---|
| U1 | Can a model read a picture by what is missing, so that the evidence is everywhere except where the answer is? | Logic of elimination, "the dog that did not bark" | "Hide the region with the answer. If the model is still right, it did not use the image" | On the round 1 models, hiding **only the needed cell** keeps 90 % or more. The needed cell gets less attention than an average cell. On round 2 images the same cut brings it to 15 % or less | round 1 models fall under 50 % |
| U2 | How long does a habit of looking last once looking stops working? | Neuroscience: recovery after a lesion | "Knockout cost shows necessity" | Suddenly hidden: 15 % or less at answers 2 to 8. After 200 further training steps with it hidden (10 % of the first training) 90 % or more on both tasks | under 50 % after 1,000 steps |
| U3 | How many text tokens does it take to carry an image? | Channel capacity | "What the prompt secures is a property of the model" | Serial, trained hidden, two prompt tokens plus m empty ones. Answer 8: m = 0 at 40 % or less, m = 16 at 95 % or more, rising in between | m = 0 is already over 80 %, or m = 16 under 60 % |
| U4 | How much attention may fall with no loss of looking? | Pharmacology: a control arm whose dose is known | "Attention to the image falls, so the model stops using it" | 16 steps. World A looks at every step, world B only in the first 8 and then repeats its own words. In A attention still falls by 10 % or more (first to last quarter) at 99 % accuracy. In B by 50 % or more | A falls under 5 %, or A and B differ by under 20 points |
| U5 | Do Qwen's boxes after renumbering average two position cues, or switch between them? | Psychophysics: cue combination against switching | "The slope of 0.38 means the ids get 38 % of the weight" | E027 `grid`. Averaging: each box's own ratio (shift found over shift expected) has one peak near 0.4, with under 20 % of boxes within 0.2 of 1 and under 35 % within 0.2 of 0 | over 50 % of boxes lie within 0.2 of 0 or of 1 |
| T6 again | Same question as T6. The toy was at fault, not the idea, so it gets one repeat | as T6 | as T6 | as T6: parallel answers 1 to 4 at 95 % or more, serial within 5 points of the formula, one cell per step 95 % or more | as T6. No third try |

## Round 2 results (2026-12-29)

Files: `results/round2/`. Two seeds for the trained cells, three for U1, one for U3 and U4.

| | Predicted | Found | Verdict |
|---|---|---|---|
| U1 | hiding only the needed cell keeps 90 % or more, and that cell gets less attention than others | two of three models: 100 %, with 0.23 to 0.35 times the attention of another cell. Third model: 78 to 95 %, attention equal. On round 2 images the cut brings the serial task to 0 to 4 %. The parallel task keeps 100 %, for another reason (see below) | **survives**, not in every model |
| U2 | back at 90 % after 200 steps | serial 9 to 10 % at answer 8 after 200 steps and 20 to 38 % after 1,000 | **killed**. The habit is hard to lose, although the same kind of network learns the task with the image hidden from the start |
| U3 | m = 0 at 40 % or less, m = 16 at 95 % or more | m = 0: 26 to 31 %. m = 2: 99 %. m = 4: 100 %. m = 16: 98 % | **survives**. The step is sharp: four text tokens carry the 16 cells, two do not |
| U4 | A falls by 10 % or more, B by 50 % or more | A 16 %, B 12 % | **killed**. The toy was also at fault: after the first repeated word, B can look the rest up again |
| U5 | one peak near 0.4, few boxes near 1 | median 0.27. Near 0: 31 %. Near 1: 8 %. In between: 47 %. A rerun: 100 % near 0. 51 boxes | **survives, weakly**. The boxes land between the two cues. A small question, parked |
| T6 again | parallel 95 or more, serial on the formula, one cell per step 95 or more | parallel 100 for the four named cells. Serial 20 to 21 % at answer 2 and 4 to 5 % at answer 3, formula with guessing 25 and 9. One cell per step 100 % | **survives** |

**What I did not predict.** The model trained with full access was hidden from the image suddenly. The parallel task kept 100 % at all eight answers in
both seeds. The serial task fell to 0 to 2 %. Same weights, same images, same number of facts. In round 1 I had tested this only on models that grew up
without the image, where the order does not matter.

## Pre-registration, round 3 (written after round 2, before any round 3 code ran)

| | Question | Borrowed tool | Belief it would break | Prediction | Killed if |
|---|---|---|---|---|---|
| V1 | Is the loss from hiding the image exactly the share of look-ups that the question does not name? | Query complexity: adaptive look-ups | "The benchmark is harder or needs more visual facts, so it needs the image longer" | Eight facts always, as w chains of depth d: 8 x 1, 4 x 2, 2 x 4, 1 x 8. One network trained with full access on all four, new seeds 10 to 13. Hidden suddenly, the right share is w / 8: 100, 50, 25 and 12.5 %, plus guessing on the rest (6 %). First links 95 % or more, later links 15 % or less | the right share is more than 10 points from w / 8 plus guessing, in any arm, in two or more of the four seeds |
| V2 | Can attention tell a model that must look at every step from one that no longer needs to? | A control arm whose dose is known | "Attention to the image shows use of the image" | U4 with the fault removed: in world B the second half writes the first half backwards, from its own text. Hiding the image there must cost under 2 points, else the toy is at fault again. Mean attention on the image in the second half of B is still over half of that in A | it is under a quarter of A |
| V3 | Is the sudden loss on the serial task need or habit? | Lesion against growing up without the part | "Knockout cost shows necessity" | On these images with the same prompt, a network trained with the image hidden reaches 95 % or more at answer 8 (seeds 10 and 11), where the suddenly hidden one has 15 % or less | under 80 % |

## Round 3 results (2026-12-29)

Files: `results/round3/`. The law was run with 20 cells, not 16, because eight chains of one look-up already use 16. This was set in the code before the run.

**V1, the law.** Eight facts in every row. Right share with the image suddenly hidden, in %. With the image visible every row is at 100.

| chains x depth | look-ups the question names | predicted share (with guessing) | seed 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|
| 8 x 1 | 8 of 8 | 100 (100) | 100.0 | 100.0 | 100.0 | 100.0 |
| 4 x 2 | 4 of 8 | 50 (52.5) | 50.4 | 50.5 | 50.4 | 50.4 |
| 2 x 4 | 2 of 8 | 25 (28.7) | 25.5 | 25.6 | 25.9 | 25.7 |
| 1 x 8 | 1 of 8 | 12.5 (16.9) | 12.9 | 13.5 | 12.9 | 13.7 |

First links 100 %, later links 0.4 to 1.4 %. **Survives** in four of four seeds.

| | Predicted | Found | Verdict |
|---|---|---|---|
| V2 | hiding the image in the idle half costs under 2 points, and attention there is still over half of a model that must look | cost 0. Attention 0.32 and 0.35 against 0.70, so 46 and 50 % | **not killed, but the prediction missed.** A model that has no use for the image still gives it a third of its attention. An even spread over all tokens would give more than that, so this may be a remainder and not a finding |
| V3 | trained hidden 95 % or more | 100 % at every answer, both seeds | **survives**. The sudden loss of 99 points is habit. The need is zero |

**Checks:** `tests/test_e035_toy.py` follows every chain through the image by hand, and shows that the cut removes all attention from generated tokens to the image
and nothing else.

## Pre-registration, round 4 (2026-12-30, written before any round 4 network was trained)

**The gap in V1.** A look-up that the question names is there also one that does not depend on an earlier answer. The two were never apart.
Round 4 mentions the cells of a dependent chain in the question, in scrambled order. Code: `run_round4.py`. Seeds 20 to 22.

| | Question | Belief it would break | Prediction | Killed if |
|---|---|---|---|---|
| W1 | Is it naming or dependence that makes the image necessary later? | "Multi-step reasoning needs repeated looking" | Marker after the slots, trained on all four questions, image suddenly hidden, later links given the right answers before them. Chain with its cells mentioned: 90 % or more. Bare chain, and chain with other cells mentioned: 15 % or less | the mentioned chain is under 50 % in two or more of three seeds |
| W2 | Does the mention still work when the network knows, before it reads the names, that it is a chain and has no need to prepare? | "The prompt reads whatever is mentioned" | Marker before the slots: under 50 % | 90 % or more. Then a mention is enough whatever the task |
| W3 | Does it work for a kind of question that the network never saw? | "This must be trained" | Trained on lists and bare chains only, marker after the slots: 80 % or more | under 50 % |

## Round 4 results (2026-12-30)

Files: `results/round4/`. Share of right answers in %, answers 2 to 8, given the right answers before them, seeds 20 to 22. With the image visible, every
question that was trained is at 100.

| trained on all four, image suddenly hidden | marker last | marker first |
|---|---|---|
| list | 100, 100, 100 | 100, 100, 100 |
| bare chain | 2.4, 0.6, 0.6 | 0.4, 0.6, 0.5 |
| **chain with its cells mentioned** | **1.5, 0.5, 0.7** | 0.7, 0.3, 0.6 |
| chain with other cells mentioned | 1.6, 0.2, 0.4 | 0.6, 0.6, 0.4 |

- **W1: killed** in three of three seeds. Mentioning the cells does nothing. In this toy it is **dependence**, not naming. V1's wording ("the question does not
  name") was too loose, and decision 0020 repeats it.
- **W2:** under 50 % as predicted, but it says nothing now, because the marker's place makes no difference.
- **W3: killed as registered** (14 %), but it is no test of the idea. These networks also fail with the image visible (14 to 18 %). They read the mentioned cells
  as a list, which is right one time in seven.

## Pre-registration, round 4b (written after round 4, before its code ran)

**What the failure suggests.** With the marker last, the slots are read before the network can know which question it is. A list needs their values. So the values
should be in the prompt for the chain too, and unused. Code: `run_round4b.py`. The networks of round 4 (`last`, trained on all four, same seeds) are trained again.

| | Question | Belief it would break | Prediction | Killed if |
|---|---|---|---|---|
| W4 | Same image and same eight slots as the mentioned chain. Only the last prompt token is changed, from chain to list. Are the eight values there with the image hidden? | "If the answer is lost without the image, the prompt did not hold it" | 95 % or more as a list, against 5 % or less on answers 2 to 8 as a chain | the list is under 80 % in two or more of three seeds |

## Round 4b results (2026-12-30)

Files: `results/round4/swap-*.json`. **W4 survives** in three of three seeds, image hidden: asked as a list on the same image and slots, all eight values are right
100 % of the time. Asked as a chain, answers 2 to 8 are right 1.5, 0.5 and 0.7 %. The values are in the prompt and the network does not use them.

**Limit.** This network never learned to look a name up in its own prompt. A language model does that all the time, so a real model may well use the mention. The toy
does not predict which.

## Conclusion

**Correction from round 4.** Read "the question does not name" in point 1 below as "depends on an earlier answer". Mentioning the cells does not help (W1), although
their values are then in the prompt (W4).

**Alive**
1. **The law (V1).** In a model used to seeing the image, hiding it costs exactly the look-ups that the question does not name. The number of facts does not matter.
2. **The ceiling (T6).** Pruning once, before the answer starts, cannot do better than the product of (B − i) / (N − i) on dependent look-ups, whatever scores the tokens.
   One cell chosen at each step is enough for all of them.
3. **Habit, not need (V3).** The same network size and prompt can carry the whole image when it has to.
4. **Reading by elimination (U1).** Two of three models gave the least attention to the very cell that held the answer, and lost nothing without it. Only when every value occurs once.

**Dead:** T1, T2 as registered, T3 as registered, T4, T5, U2, U4. **Parked:** U3 (true only for models trained without the image), U5, V2.

**Is the law obvious?** Afterwards, partly: nobody can look up a thing before knowing which. What is not obvious is that the loss is all or nothing, that eight facts cost
nothing, and that the loss is habit (V3). I had predicted the wrong version of it in T3.
**Is it known?** Searched 2026-12-29. Not found in arXiv 2607.12815, 2604.12358 (DSTP, which says that the needed region moves but gives no rule) or 2612.18988. Parts of these were read
as machine summaries only. The theory for text is known (pointer chasing in transformers, arXiv 2402.09268 and 2604.17935). A full search is due before any claim.
**Searched again on 2026-12-30** (seven searches, six papers read by subagents, partly as machine summaries, so a miss is possible).

| Result | Already known? |
|---|---|
| Dependent look-ups are lost, independent ones kept, at the same number of facts (V1) | not found |
| Mentioning the cells does not help (W1) | not found |
| The values are in the prompt and unused (W4) | **partly.** 2607.03358 (Qwen3-VL-4B and others, one answer per question): text tokens hold enough to answer, and for naming an object the model still reads the image directly. Not for look-ups in a chain |
| One-time pruning has a ceiling on dependent look-ups (T6) | the need to choose again is known (DSTP, VisionPulse). The ceiling was not found |

Following a path in an image is an existing test of models that see it (TraversalBench, 2604.10999). That is not our question.

**Limits.** These are networks of four layers on made up images. In a model of 36 layers the prompt may work out more than one link ahead, so the real number to
measure is how many. Nothing here is evidence about Qwen or GLM, except T5 and U5, which use E027's boxes.
