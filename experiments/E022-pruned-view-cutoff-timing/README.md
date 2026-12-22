# E022: the image cutoff on a pruned view

- **Question:** why E013 differs from ViMoD (research/vimod_vs_e013.md). **Gate:** G23. **Requires:** G14.
  **Pre-registered:** 2026-12-22, before any E022 run.
- **Comes from:** E013 (hiding the image after 25 % of the trace changes few answers, near rerun noise) against
  ViMoD (arXiv 2610.12060), which gains on MathVerse by looking back during reasoning. ViMoD prunes from the start,
  so a look back may repair a degraded first look (recovery) rather than meet a standing need.

## Design
E013's cutoffs, on FastV 1/3 from the start: FastV's kept set until t = floor(λ·T), then no image, for
λ ∈ {0, 0.25, 0.5, 0.75}. Problems: the 67 where G11's full and FastV runs both finished; T and the reference
answer are G11's FastV run. Noise floors: E013's unmasked reruns of the same two methods.

## Pass rule (G23)
At λ = 0.5: D = (changed, pruned view − FastV rerun noise) − (changed, full view − full rerun noise).
- **recovery (pass):** D ≥ 10 points and the 95 % CI above 0.
- **opposite:** D ≤ −10 points and the CI below 0.
- **unresolved:** otherwise.

## Limits
67 problems and a 17.9 % FastV rerun change: only differences of about 20 points can be resolved. `unresolved` is
the likely outcome for a small effect and is not evidence of no effect.

## Cost
About 4 GPU-hours.

## Runs
| date | condition | run directory | commit | result |
|---|---|---|---|---|

## Gate decision
Not run (2026-12-22, decision 0015): it can only resolve differences of about 20 points.
