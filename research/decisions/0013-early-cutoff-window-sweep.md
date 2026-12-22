# 0013: early cutoffs and a window sweep for the detector test (2026-12-22)

Status: built as E021 (G22), thresholds awaiting approval (queue P6).

The human's to-do of 2026-12-22 says this was written up as decision 0013 and committed locally but not pushed.
That file is not on this laptop. This one is reconstructed from the to-do; if the other copy turns up, keep it and
reconcile the two.

- G15 (E014) found no reaction of DSTP's score (AUROC 0.507) for cutoffs from 25 % of the trace on, where E013
  says the image barely matters. So it could not separate a blind detector from nothing to detect.
- Sweep the cutoff finely early (λ = 2, 5, 10, 15, 25 %) and the window within W_max = min(128, λ·L), and check
  whether the score's drop follows the answer-flip rate over λ. Needs new generation at the early cutoffs.
- As built: [E021](../../experiments/E021-early-cutoff-detector-window-sweep/).
