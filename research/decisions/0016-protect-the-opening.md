# 0016: test the paper's recommendation in free generation, on fresh problems and a second model

- **Date:** 2026-12-23
- **Status:** accepted. **Delegated:** the human asked for whatever makes the paper strong enough for the main track. The
  agent chose the designs and thresholds, and the human can change them until a run exists.

## Context
The draft had three weaknesses a reviewer would raise first. It recommends protecting the opening of the trace but tested
that only on replayed traces. Its samples (83 to 100 problems) leave DSTP's gain unresolved. It uses one model.

## Decision
- **E024 (G25):** a 100-problem check on dev, then **E025 (G26):** 300 unused problems, six conditions, and **E026 (G27):**
  150 of them on Qwen3-VL-8B-Thinking.
- **DSTP's window now starts at step l+1** (`apply_from: next`), as Fig. 6(b) of the paper draws it. See
  [0008](0008-pruning-faithfulness-gates.md).
- **E025 replaces three DSTP reruns** queued in 0015: E010 Vision Dominant (now on 300 problems with every baseline from
  the same software), E010 Vision Only (it had no same-version baseline) and E011 (at ceiling, so it cannot tell methods
  apart). This saves about 11.5 h. E015's `dstp` rerun (about 2 h) stays.
- **The 16k-cap rerun** the draft asked for is part of E025.

## Consequences
- Order once the human lifts the pause: E023, E024, E019, E015 `dstp`, E025, E026, E021. About 85 h of wall time in
  sequence, so E025 should start by 27 December for the 4 January deadline.
- If time runs short, drop E021 first, then E026.
- If the schedule does not win, the paper keeps its diagnosis and reports that the replay result did not carry over.
