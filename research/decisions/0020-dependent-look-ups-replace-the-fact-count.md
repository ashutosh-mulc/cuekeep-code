# 0020: Dependent look-ups replace the number of facts

- **Date:** 2026-12-29
- **Status:** accepted 2026-12-30 for the real model test (E036), with the correction below. The claim itself is open

## Context
The human judged the current findings too obvious for a paper and asked for sharp questions with exact answers, tested on a toy with known truth, with failures killed and
kept. E035 did this in three rounds. The plan proposed earlier the same day was to hold the image fixed and raise the number of visual facts a question needs.

## Options considered
1. **Raise the number of facts** (the earlier plan). In the toy the number does nothing: eight facts cost 0 points when the question names them. A test that raises the number and
   lets the dependence grow with it would have given a clean looking wrong answer.
2. **Hold the number of facts fixed and change how many the question names.** In the toy the loss follows this share exactly (100, 50, 25, 12.5 %), in four of four seeds.
3. **Attention over time, deflated or raw.** Killed: it tracks neither the need nor its absence.

## Decision
Proposed: drop option 1, take option 2 to real models as the next experiment. One picture, eight facts in every arm, as 8 x 1, 4 x 2, 2 x 4 and 1 x 8 chains.

## Killed, and why
| Idea | Why it died |
|---|---|
| Attention to the image falls only because the text grows | Trained look-ups are sharp and hardly dilute. The corrected value is off by more than half |
| Dependent look-ups are impossible without the image | A network that never had the image during writing does them all. The prompt can carry the whole picture |
| Empty prompt tokens would rescue a model | Nothing to rescue in the first toy. In the second, a step at four tokens, but only for models trained that way |
| Wrong boxes after renumbering are right boxes in other coordinates | Converting them back leaves 9 right instead of 31 |
| A model quickly unlearns the habit of looking | After 1,000 more steps it is still wrong on most late look-ups |
| Mean attention shows whether the image is still used | A model with no use for it still gives it a third of its attention |

## Correction (2026-12-30, E035 rounds 4 and 4b, toy only)
- It is dependence, not naming. A chain whose cells are all mentioned in the question, in scrambled order, still loses every later link (1.5 % right or less, three seeds).
- The values are in the prompt all the same. Asked as a list on the same image and slots, they are right 100 % of the time. So the loss is not missing information.
- The real model test needs four arms, not one series: list, bare chain, chain with its cells mentioned, chain with other cells mentioned.

## Consequences
- The paper question becomes: does a model lose what the question did not tell it to look for, and nothing else? It gives a number to measure in each real model: how many links ahead the prompt works out.
- It would be killed if real models lose as much on eight named facts as on a chain of eight, or if the loss follows the number of facts.
- It also gives one-time pruning a ceiling that no token scorer can pass. This is a statement about the task, not another pruning method.
- E034 has no role in this plan. Checked again on 2026-12-30: E033 is closed by its own rule, and E034 is not to be built unless the human asks
  ([experiment_design_case.md](../experiment_design_case.md)).
