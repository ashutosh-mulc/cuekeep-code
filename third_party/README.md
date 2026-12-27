# Third-party code: provenance and licenses

Record the **pinned commit**, the **license**, and **what we took** before copying any code. Vendored
code goes under `src/cuekeep/...`, with a header comment naming the source and the commit.
Checkouts used as references live in `third_party/src/` (gitignored).

| Project | URL | License | Pinned commit | How we use it | Status |
|---|---|---|---|---|---|
| VLMEvalKit | github.com/open-compass/VLMEvalKit | Apache-2.0 | `fb1923f48a6246a423303ca155158314197fa8eb` (2026-12-25) | `relaxed_correctness` from `vlmeval/dataset/utils/vqa_eval.py` (which follows pix2struct's metric) reproduced as `vlmeval_relaxed` in `src/cuekeep/eval/wherewhat_scoring.py`, so that E029 judges ChartQA as the VisionPulse paper did. E029 does not install or run the kit | for E029 |
| VLM2-Bench | github.com/vlm2-bench/VLM2-Bench | Apache-2.0 (code; the HF dataset's license not checked) | `7624b77` (2025-05-20; still HEAD on 2026-11-15) | No code copied. `legacy/vlm2_gate0/run_gate0.sh` runs the official eval scripts from a clone (`BENCH`), and `vlm2_native.py` mirrors its Qwen test script's prompt | reference |
