# 0017: MathVerse scorer version 3

- **Date:** 2026-12-23
- **Status:** accepted (the human asked for the fix). Applied in the laptop's working tree, not yet committed.

## Context

Reading the answers behind E013's table turned up nine verdicts that version 2 got wrong:

- `-x^2-2x+1` marked wrong against `f(x)=-(x+1)^2+2` (problem 2474 in four conditions).
- A domain and range given without their two labels marked wrong (2424).
- The article "A" read as option A in a cut off answer (184).
- A letter read from a list of choices or from "point B" in cut off forced answers (1459, 1269, 1219).

It was done after E013 was analysed and the paper drafted, so what the fix does to the numbers was known. The
search for errors covered the answers behind the reported table and was not a check of every verdict.

## Options considered

1. **Report version 2 and list the errors.** Nothing changes after the data, but the reported numbers are known to
   be wrong.
2. **Change the rules (chosen).** General rules, not a list of problem ids, checked on every saved output.

## Decision

`src/cuekeep/eval/mathverse_scoring.py`, `SCORER_VERSION = 3`:

- Two answers that are the same polynomial count as equal.
- A domain and a range may be given as two intervals without labels.
- A capital letter that nothing marks as the choice counts only on the last line, on a line of its own or at the
  head of a line as in "B. 5.46" (not within a list). It never counts as the article "A" or right after "point",
  "vertex" or "angle".

## Consequences

- On E013's saved outputs (583 own and 61 forced answers) exactly the nine verdicts change. Nine further answers
  are now read as no letter instead of a stray one, and were wrong under both versions.
- E013, image hidden from T/4 against the rerun: -8.4 points (p = 0.039) becomes -7.2 (p = 0.11).
- E010's full outputs are not on the laptop. Its multiple choice verdicts can change when it is rescored on the
  server (checklist step 1). The report lists how many did.
- Version 3 reads fewer stray letters than version 2. It gives no letter for a choice named mid answer and followed
  by more text, without the word "answer", "option" or "choice", as in "B is the right one. The others do not fit."
  None of the saved outputs is of this kind.
- No gate is decided again. E021 and E024 to E026 have not run and carry an amendment.
