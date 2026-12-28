"""A tiny fake MathVerse for dry runs, with the real columns and versions, so the loader, the scorer and the
runner take the same path as on the server. The pictures are simple drawings and the answers mean nothing to
the tiny random model.

    python -m cuekeep.testing.fake_mathverse <out_dir> [--n 4]"""

from __future__ import annotations

import argparse
from pathlib import Path


def build(out: Path, n: int = 4, size=(352, 288)) -> Path:
    """Save a small made up MathVerse dataset to `out`, for dry runs."""
    from datasets import Dataset, Features, Image, Value
    from PIL import Image as PILImage
    from PIL import ImageDraw

    cols = [
        "sample_index",
        "problem_index",
        "problem_version",
        "question",
        "answer",
        "question_type",
        "metadata",
        "query_wo",
        "query_cot",
        "question_for_eval",
    ]
    rows = []
    for p in range(1, n + 1):
        mc = p % 2 == 1
        answer = "B" if mc else str(3 * p)
        for version in ("Vision Dominant", "Vision Only"):
            img = PILImage.new("RGB", size, (255, 255, 255))
            d = ImageDraw.Draw(img)
            d.polygon([(40, 240), (300, 240), (40 + 20 * p, 60)], outline=(0, 0, 0), width=3)
            d.text((20, 20), f"problem {p}" + (" A:1 B:2 C:3 D:4" if version == "Vision Only" else ""), fill=(0, 0, 0))
            q = "" if version == "Vision Only" else f"Find the length of side x in the triangle (problem {p})."
            if mc and q:
                q += " Choices: A:1 B:2 C:3 D:4"
            cot = (
                (
                    "According to the question shown in the image, please first conduct reasoning, and then answer "
                    "the question."
                )
                if version == "Vision Only"
                else f"{q} First reason step by step, then answer."
            )
            rows.append(
                {
                    "sample_index": str(len(rows) + 1),
                    "problem_index": str(p),
                    "problem_version": version,
                    "question": q,
                    "image": img,
                    "answer": answer,
                    "question_type": "multi-choice" if mc else "free-form",
                    "metadata": "{}",
                    "query_wo": cot,
                    "query_cot": cot,
                    "question_for_eval": q,
                }
            )
    feats = Features({**{c: Value("string") for c in cols}, "image": Image()})
    out = Path(out)
    Dataset.from_list(rows, features=feats).save_to_disk(str(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    print(f"[fake_mathverse] {build(Path(a.out), a.n)}: {a.n} problems x 2 versions")


if __name__ == "__main__":
    main()
