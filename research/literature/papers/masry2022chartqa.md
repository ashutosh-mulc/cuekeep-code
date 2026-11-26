---
citekey: masry2022chartqa
title: "ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning"
authors: "Masry, Ahmed; Long, Do Xuan; Tan, Jia Qing; Joty, Shafiq; Hoque, Enamul"
year: 2022
venue: "Findings of the Association for Computational Linguistics: ACL 2022, pages 2263–2279"
arxiv: ""
doi: "10.18653/v1/2022.findings-acl.177"
tags: [benchmark, charts, data-tables]
read_status: queued        # metadata and data layout checked 2026-11-26; paper not read
code: "https://github.com/vis-nlp/ChartQA (GPL-3.0)"
---

# ChartQA

**One-line:** chart question answering with human-written and machine-generated questions over real
charts (Statista, Pew, OWID, OECD), released with underlying data tables and mark annotations.

## Release (checked 2026-11-26)
- GitHub `ChartQA Dataset/{train,val,test}/` with `png/`, `tables/` (one CSV per chart),
  `*_human.json` and `*_augmented.json`. The full version, with `annotations/` (bounding boxes of marks,
  axis and plot-area info; PlotQA-like), is a zip on HF `ahmed-masry/ChartQA`.
- The HF parquet copies (`ahmed-masry/ChartQA`, `HuggingFaceM4/ChartQA`) do not include the tables.
- License: GPL-3.0 (repo LICENSE; both HF cards). No terms found for the chart sources.
- The CSV column layout is not documented on these pages.

## Relevance
Candidate source of tables for G12's counterfactual pairs (decisions/0008). Use is pending the human's
clearance; the synthetic fallback is the default.
