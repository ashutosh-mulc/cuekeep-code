# E036: Which look-ups survive when the image is hidden from everything the model writes?

- **Created:** 2026-12-30 · **Status:** ☐ built, not run · **Resolves:** Q36, and part of Q34
- **Provenance:** [provenance.yaml](provenance.yaml) · **Tier:** gate G36 ([config.gate.yaml](config.gate.yaml)). No main tier yet, its form depends on the verdict.

## Pre-registration (2026-12-30, written before any run on a real model)

**Question.** Hiding the image from the generated tokens costs 32 to 38 points on MathVerse (E028). Is that because a look-up **depends** on an earlier answer,
because the prompt never **mentioned** what to look up, or because the prompt holds little of the image at all? Each answer points to a different method.

**Why now.** In the toy ([E035](../E035-toy-tests-of-sharp-questions/), rounds 3 to 4b) dependent look-ups were lost and independent ones kept. Mentioning the boxes did not
help, although their values were then in the prompt. That network never learned to look a name up in its own prompt. A language model does so all the time, so the
toy does not predict the outcome here.

### The test

A picture shows 20 boxes, each with a letter and an arrow to another letter ([lookups.py](../../src/cuekeep/data/lookups.py)). Every question needs eight look-ups,
written as lines `Box B -> K`.

| Question | The prompt mentions | The look-ups |
|---|---|---|
| `list` | eight boxes | those eight, one by one (independent) |
| `chain` | the same eight boxes: the start, three or four later boxes of the route, and boxes off the route | follow the arrows eight times (dependent) |
| `bare` | only the start | the same route |
| `all` | all 20 boxes | the same route |

- `list` and `chain` are the same tokens up to the prompt's last sentence.
- **The main contrast is inside one prompt:** later links of `chain` whose box is mentioned, against later links whose box is not. Which links are mentioned is random.
- **How it is read.** The right lines are given one after another, and the model's choice among 22 letters is read at each value, in one pass per question. One miss
  does not spoil the next look-up. Nothing is generated.
- **Access** ([lookup_access.py](../../src/cuekeep/analysis/lookup_access.py)): image visible, hidden from everything written (the mask of E028), hidden from the prompt's last sentence on
  as well (`tail`), and hidden from every word (`never`, which measures guessing).
- **Models.** Qwen3-VL-4B-Thinking and GLM-4.1V-9B-Thinking decide. Qwen3-VL-4B-Instruct is reported. For the thinking models the lines stand inside the reasoning.
- **Sample.** Pictures 0 to 99, the development pictures. 800 look-ups for `list`, 350 mentioned and 350 other later links for `chain`, per model.

### Verdict per model, the first rule that fits

All with the image hidden from everything written, in % of look-ups right, except `list_tail`.

| Verdict | Rule |
|---|---|
| `invalid` | under 90 with the image visible in any question, or over 20 by guessing in any group |
| `prompt_holds_little` | `list` under 50 |
| `looks_ahead` | later links not mentioned at 70 or more |
| `mention_rescues` | mentioned links at 70 or more, and at least 20 points above the others with the 95 % interval above 0 |
| `there_but_unused` | `list_tail` at 70 or more, and mentioned links at 30 or less |
| `mixed` | anything else |

Intervals resample whole pictures, 10,000 times. A share whose interval contains its cutoff is flagged, and a flagged verdict goes to the human.

**G36 passes** when Qwen Thinking and GLM both give `mention_rescues`, or both give `there_but_unused`.

### What each outcome decides

| Outcome in both families | What we do next |
|---|---|
| `mention_rescues` | Build a method without training: the prompt names what matters, then the image is dropped. If `all` is at 70 or more too, naming everything is enough. If not, we need a way to choose what to name |
| `there_but_unused` | Build a small fine-tune that teaches the model to use what its prompt holds. In the toy this habit was slow to change (U2: 20 to 38 % after 1,000 more steps) |
| `prompt_holds_little` | The idea of decision 0020 is dead. The image has to be read again while writing, and E030 says how |
| `looks_ahead` | The idea is dead too, in the other direction. MathVerse's loss then has another cause |
| `mixed`, or the two families differ | The human decides, with the tables |
| `invalid` | One rescue: larger boxes (`lookups.cell=[288,192]`), as a dated amendment. If that fails too, the picture is not usable |

### Prediction

- Image visible: 95 or more in every question. A 0.8B model (Qwen3.5-0.8B) read 88 to 100 % of three pictures on the laptop, image visible only, while the test was built.
- Later links that are not mentioned: 20 or less.
- `list`: 50 to 80.
- Mentioned links: **within 15 points of `list`**, against the toy, which says about 0. While a mention is read, the model cannot know yet which question follows.
- I do not predict the verdict. It depends on which side of 70 the mentioned links fall.

### Does not test

- Accuracy in free writing, long reasoning, or natural images. A verdict here says what to build, not that it works on MathVerse.
- Which layers or heads carry the values. `tail` shows only that they are in tokens the two questions share.
- Thinking against not thinking in general. Only Qwen has both kinds here.

### Is it already known?

Searched 2026-12-30, before any run: seven searches, six papers read by subagents and partly as machine summaries, so a miss is possible. Check them before citing.
- arXiv 2611.38851 hides the image from generated tokens after a clean prompt (Qwen3-VL-4B-Instruct, MMStar math 72 to 55). Four facts asked in a later question were not
  recoverable from the prompt. No chains, no mention, no thinking model.
- arXiv 2607.12815 shows that text which already states the needed attributes removes the need for the image. Here the text gives names only, never a value.
- arXiv 2607.03358 (Qwen3-VL-4B, InternVL3.5-4B, LLaVA-1.5-7B, one-token answers): the question's words hold enough of the image to answer, and the model can fall back on them when
  its direct path is blocked. So **`list` surviving would not be new.** It is our control. The paper names multi-step visual reasoning as untested.
- arXiv 2505.22200 (from the search result only, not read): models give an object's image tokens and its name in the text a shared tag. This makes `mention_rescues` plausible.
- arXiv 2606.28864 and 2611.23769: when the image can be dropped, and how to keep it for later questions. No chains, no mention.
- **What was not found in any of them:** the same number of look-ups, dependent against independent. And whether a mention that asks nothing makes a later look-up possible.
  These two are what E036 adds.

### Cost (estimate)

14 passes of about 650 to 800 tokens per picture. E032's replay on a T4 took about 10 s per pass of 4,200 tokens for Qwen 4B, so 100 pictures should take well under an hour per
model there and less on the server. The smoke run measures it. **Stop and ask** above 3 hours in total.

## Runs

| Run dir | Date | What | Status |
|---|---|---|---|
| (temporary folder) | 2026-12-30 | `./ck dryrun E036`, tiny random models | passed. Verdict `invalid`, as it must be for a model that cannot read |

## Results

_None yet._

## Gate decision

_Pending._

## Conclusion

_Pending._
