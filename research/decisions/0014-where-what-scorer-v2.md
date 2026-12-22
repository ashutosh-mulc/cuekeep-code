# 0014: where-vs-what scorer version 2 (2026-12-22)

Status: applied in the working tree. Which version decides G19 matters only if the two disagree (queue item P1).

## What changed (`src/cuekeep/eval/wherewhat_scoring.py`, `SCORER_VERSION = 2`)
- ChartQA (F1): for a numeric gold, a `%` on one side only is read as a unit ("56.6%" matches 56.6). For a text
  gold, a final full stop is ignored ("U.S." matches "U.S"). pix2struct's own reading is kept per row as `official`.
- TextVQA (F5): `correct` means at least three references agree (it was effectively four). `score`, which the gates
  read, is unchanged.
- RefCOCO and CountBenchQA scoring: unchanged.
- Gate analyses score version-1 rows again from `outputs.jsonl.gz`, for every condition alike, and also report the
  verdict on the stored version-1 scores (`scorer_v1/*`, `scorer/verdict_depends_on_version`).

## When, and what had been seen
- Raised by the code review the human pasted on 2026-12-22, from E016's stored answers.
- It comes after G17 and G18 were decided. Re-analysed: G18 unchanged. G17's verdict unchanged; its ChartQA floor
  moves 68 → 75 (Thinking) and 61 → 62 (Instruct). Rows changed: 7 Thinking-Full, 1 Instruct-Full.
- It is made before G19 is decided. E018's runs were decoded on the laptop at 12:26 on 2026-12-22; the scorer file
  was last edited about two minutes later. The session that made the change had not opened any E018 result, and the
  rules were fixed from the review and E016 alone.
- It departs from the pre-registered metric (pix2struct relaxed accuracy), so both readings are reported.
  Q30's lenient audit (`scripts/audit_wherewhat.py`) stays a separate sensitivity analysis.
