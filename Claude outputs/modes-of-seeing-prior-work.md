# Modes of seeing: who has already done what

25 December 2026. Separate from CueKeep. The papers marked * were searched in their full text, not read end to end. The rest are from abstracts (not read in full).

## Short answer

The broad idea is taken. "Reading and gist need different processing" has been argued and partly tested. What I did not find is one study that takes the same page and the same model, changes only the task, and shows what changes inside.

## Your ideas against the papers

| Idea | Closest work | What it shows | Status |
|---|---|---|---|
| Fixed raster order is wrong, humans follow meaning | [Wei 2026](https://doi.org/10.48550/arXiv.2601.20552)*, DeepSeek-OCR 2 | Almost your motivation. An encoder that reorders tokens by content, trained with 80 % OCR data | Taken for documents |
| Scramble the tokens: reading breaks, glancing survives | [Lee 2024](https://doi.org/10.48550/arXiv.2410.04751)* | LLaVA-OneVision loses 35.3 points on ChartQA, 0.3 on Q-Bench. The paper's headline is "permutation invariant" | Partly done, not framed your way |
| Same | [Qi 2025](https://doi.org/10.48550/arXiv.2503.17349)* | LLaVA-1.5 loses 0.2 to 2.7 points when shuffled. No reading task in that table | Partly done |
| Where the model looks while transcribing | [Huangfu 2026](https://doi.org/10.48550/arXiv.2609.21543)* | OCR heads attend to the evidence for the current output. Removing them hurts far more than removing random heads | Done |
| Special heads for reading | [Baek 2025](https://doi.org/10.48550/arXiv.2505.15865)*, EMNLP | OCR heads exist and differ from text retrieval heads. Huangfu finds a strong overlap instead | Contested |
| Reading is separate from other seeing | [Steinberg 2026](https://doi.org/10.48550/arXiv.2602.22918)* | In Qwen3-VL-4B, removing the OCR signal improves counting by up to 6.9 points | Strong support for you |
| The task picks the path | [Salazar 2026](https://doi.org/10.48550/arXiv.2607.03358)* | Two routes for image information, chosen by task. Tested on recognition, relations and localization, not reading | Partly done |
| Parallel and serial seeing | [Haputhanthri 2026](https://doi.org/10.48550/arXiv.2605.25427)*, and [Budny 2025](https://doi.org/10.48550/arXiv.2509.25142) | Humans have both modes. Models are weak at the serial one | Taken for objects and counting |
| The patch grid is the bottleneck | [Zhang 2026](https://doi.org/10.48550/arXiv.2604.09687)* | Errors follow patch boundaries, but the encoder keeps more than the model says | Done, and only half supports you |
| Order matters and can be learned | [Kutscher 2025](https://doi.org/10.48550/arXiv.2505.23751), NeurIPS | A learned patch order gains up to 3 points on ImageNet and 13 on satellite images | Done for classifiers |
| A tokenizer that adapts to the question | [Mao 2025](https://doi.org/10.48550/arXiv.2506.03643) | Variable token count, with a version guided by the question | Exists, about token count |

## What looks open

1. Same page, same model, two tasks (transcribe it, or say what kind of page it is), with token order and token position changed separately. Lee's shuffle mixes the two.
2. Hiding the current word's patches at the moment it is written, to see if the model still writes it. I did not find this for full transcription.
3. One account that covers reading, counting and gist together, rather than one paper for each.

## Boring explanations to rule out first

- Resolution: small text is simply lost.
- Difficulty: transcription needs every detail and gist does not, so any damage hurts it more. Compare with an equally hard task that has no reading order.
