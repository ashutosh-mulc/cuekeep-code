# E016 exploratory follow-ups (not pre-registered; decide nothing)

100 items per dataset, the same items in every condition. Thinking = Qwen3-VL-4B-Thinking (8,192-token cap),
Instruct = Qwen3-VL-4B-Instruct (512). Scores are the pre-registered metrics unless a row says otherwise.

## A. No image: what the models answer, and why some items still score

| condition | score | answer parsed | most common answers | items above 0, and why |
|---|---|---|---|---|
| t-refcoco-blank | 0.0 | 10 | `(none)` 90, `[0.0, 0.0, 997.0, 997.0]` 5, `[0.0, 0.0, 998.0, 998.0]` 2 | none |
| t-textvqa-blank | 3.3 | 98 | `none` 44, `nothing` 19, `unknown` 12 | an answer the question suggests 4 |
| t-countbench-blank | 0.0 | 100 | `0` 99, `1` 1 | none |
| t-chartqa-blank | 11.0 | 98 | `0` 19, `none` 12, `no` 7 | a year (5 % tolerance) 7, yes/no 4 |
| i-refcoco-blank | 7.0 | 99 | `[0.0, 0.0, 1000.0, 1000.` 13, `[10.0, 10.0, 988.0, 988.` 7, `[10.0, 10.0, 990.0, 990.` 6 | near-whole-image box, target over half the image 4, box where the words point (right, bottom) 3 |
| i-textvqa-blank | 5.9 | 100 | `none` 18, `nothing` 17, `12:00` 4 | an answer the question suggests 7 |
| i-countbench-blank | 1.0 | 100 | `0` 99, `2` 1 | a guessed count 1 |
| i-chartqa-blank | 10.0 | 100 | `0` 19, `no` 5, `100` 5 | a year (5 % tolerance) 7, yes/no 3 |

ChartQA has 7 items whose answer is a year. Relaxed accuracy reads a year as a number with 5 % tolerance, so any year within about ±100 years of the gold counts as correct. Without the image, Thinking answered 2019 for 2017, 2023 for 2021, 2010 for 2019, 1933 for 2001, 2010 for 1978, 2019 for 2017, 2010 for 2015: all 7 were scored correct. These items cannot show a reading loss.

## B. Thinking against Instruct on Full, paired per item

| dataset | Thinking | Instruct | Thinking − Instruct, pts [95% CI] | items Thinking / Instruct better | p (exact sign) |
|---|---|---|---|---|---|
| refcoco | 88.0 | 87.0 | +1.0 [-6.0, +8.0] | 7 / 6 | 1 |
| textvqa | 77.0 | 84.4 | -7.4 [-13.3, -1.8] | 5 / 15 | 0.041 |
| countbench | 91.0 | 81.0 | +10.0 [+3.0, +17.0] | 12 / 2 | 0.013 |
| chartqa | 79.0 | 71.0 | +8.0 [-3.0, +19.0] | 19 / 11 | 0.2 |
| chartqa, format-lenient | 92.0 | 73.0 | +19.0 [+10.0, +27.0] | 21 / 2 | 6.6e-05 |

Thinking writes a unit or a qualifier where ChartQA's gold has none ("56.6%" for 56.6) far more often than
Instruct does, and the official metric marks those wrong. The ChartQA comparison between the models therefore
depends on formatting. Gates compare conditions within one model, where this matters only if pruning changes
how the model formats its answers.

## C. TextVQA items on which Thinking and Instruct differ

| item | Thinking: answer (score) | Instruct: answer (score) | most common references |
|---|---|---|---|
| textvqa-3901 | `ARMY` (0.0) | `sports` (1.0) | sports (10) |
| textvqa-1483 | `WELCOME USBB BOWLERS` (0.0) | `welcome usbc bowlers` (1.0) | welcome usbc bowlers (7), alfresco fridays (1) |
| textvqa-3952 | `Timofey Evgrafovich Drozhzhin` (0.0) | `yes` (1.0) | yes (4), not a question (2) |
| textvqa-4953 | `TX` (0.0) | `t` (1.0) | t (10) |
| textvqa-536 | `USA` (0.0) | `india` (1.0) | india (10) |
| textvqa-4918 | `CCS-12` (0.0) | `ccsg-12` (0.9) | unanswerable (6), ccsg-12 (3) |
| textvqa-890 | `11:20` (0.3) | `11:19` (1.0) | 11:19 (6), 3:52 (1) |
| textvqa-3965 | `GoWest!` (0.3) | `go west!` (1.0) | go west! (4), go west (3) |
| textvqa-577 | `1988` (0.0) | `1905` (0.6) | unanswerable (5), 1805 (3) |
| textvqa-161 | `Pringles` (0.6) | `stix` (1.0) | stix (6), stik (1) |
| textvqa-4691 | `wolnut` (0.6) | `walnut` (1.0) | walnut (3), wolnut (2) |
| textvqa-4566 | `Jet Star` (0.6) | `jet star imperial` (1.0) | jet star imperial (8), jet star  (1) |
| textvqa-1643 | `classical` (0.0) | `classical music` (0.3) | world-class (5), richest (1) |
| textvqa-3391 | `None` (0.0) | `27` (0.3) | 16 (7), unanswerable (2) |
| textvqa-4534 | `stop sign` (0.9) | `stop` (1.0) | stop (5), stop sign (2) |
| textvqa-1222 | `10:45` (0.3) | `7:45` (0.0) | 6:45 (8), 10:45 (1) |
| textvqa-523 | `COOLER` (0.3) | `clear` (0.0) | clear cooler (4), asahi clear cooler (3) |
| textvqa-4367 | `Hong Kong Phooey` (0.6) | `saturday morning ca..` (0.0) | sublime (3), hong kong phooey sublime (2) |
| textvqa-1366 | `subway schedule` (0.6) | `live subway schedule` (0.0) | subway schedule (2), live subway (1) |
| textvqa-4471 | `car wash` (0.9) | `hand car wash` (0.3) | car wash (3), auto shop (tyres, breaks, servicing, hand car wash) (1) |

Thinking scores lower on 15 of these 20 items. Most are misread or partly read text (`CCS-12`
for ccsg-12, `WELCOME USBB BOWLERS` for welcome usbc bowlers, `11:20` for 11:19) or an answer to another
reading of the question (`stop sign` for stop, `Pringles` for stix). Only `GoWest!` (go west!) is a matter of
form. The TextVQA gap between the models is in the answers, not in the metric.
