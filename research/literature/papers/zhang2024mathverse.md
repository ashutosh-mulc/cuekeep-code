---
citekey: zhang2024mathverse
title: "MathVerse: Does Your Multi-modal LLM Truly See the Diagrams in Visual Math Problems?"
authors: "Zhang, Renrui; Jiang, Dongzhi; Zhang, Yichi; Lin, Haokun; Guo, Ziyu; Qiu, Pengshuo; Zhou, Aojun; Lu, Pan; Chang, Kai-Wei; Gao, Peng; Li, Hongsheng"
year: 2024
venue: "ECCV 2024 (per the arXiv comments field: \"Accepted by ECCV 2024\")"
arxiv: "2403.14624"
doi: "10.48550/arXiv.2403.14624"
tags: [benchmark, visual-math, diagram-dependence]
read_status: queued        # metadata and data layout checked 2026-11-26; paper not read
code: "https://mathverse-cuhk.github.io"
---

# MathVerse

**One-line:** visual math problems, each in five versions that move information from text to diagram
(Text Dominant, Text Lite, Vision Intensive, Vision Dominant, Vision Only), to test whether models
read diagrams.

## Data (checked 2026-11-26 on HF `AI4Math/MathVerse`, testmini)
- 3,940 rows = 788 problems × 5 versions. Fields: sample_index, problem_index, problem_version,
  question, image, answer, question_type, metadata, query_wo, query_cot, question_for_eval.
- Vision Only: `question` is empty, and `query_cot` reads "According to the question shown in the
  image…". The question and its answer choices are in the image.
- `question_for_eval` for Vision Only holds the Vision Dominant question text.

## Relevance
G11's benchmark (decisions/0008). The version determines what a blank-image control measures.
