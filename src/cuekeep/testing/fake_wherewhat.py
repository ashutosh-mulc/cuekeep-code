"""Tiny fake copies of the four "where vs what" datasets for dry runs, with the real columns. The pictures are
simple drawings and the answers mean nothing to the tiny random model.

    python -m cuekeep.testing.fake_wherewhat <out_dir> [--n 4]"""

from __future__ import annotations

import argparse
from pathlib import Path


def _image(i: int, size=(320, 256)):
    """A simple test image with a few circles and some text."""
    from PIL import Image as PILImage
    from PIL import ImageDraw

    img = PILImage.new("RGB", size, (250, 250, 250))
    d = ImageDraw.Draw(img)
    for k in range(i % 4 + 2):
        x = 30 + 60 * k
        d.ellipse([x, 120, x + 40, 160], outline=(0, 0, 0), width=3)
    d.text((10, 10), f"item {i}: 12.5%", fill=(0, 0, 0))
    return img


def build(out: Path, n: int = 4) -> Path:
    """Save small made up versions of the four where vs what datasets under `out`, for dry runs."""
    from datasets import ClassLabel, Dataset, Features, Image, Sequence, Value

    out = Path(out)
    rows = [
        {
            "question_id": str(1000 + i),
            "image": _image(i),
            "question": "Please carefully observe ...",
            "answer": [f"circle number {i % 3 + 1}", "a circle"],
            "bbox": [30.0 + 60 * (i % 3), 120.0, 40.0, 40.0],
            "file_name": f"fake_{i}.jpg",
        }
        for i in range(n)
    ]
    Dataset.from_list(
        rows,
        features=Features(
            {
                "question_id": Value("string"),
                "image": Image(),
                "question": Value("string"),
                "answer": Sequence(Value("string")),
                "bbox": Sequence(Value("float32")),
                "file_name": Value("string"),
            }
        ),
    ).save_to_disk(str(out / "refcoco"))
    rows = [
        {
            "image_id": f"img{i}",
            "question_id": 2000 + i,
            "question": "what is written at the top?",
            "image": _image(i),
            "answers": [f"item {i}"] * 6 + ["item"] * 4,
        }
        for i in range(n)
    ]
    Dataset.from_list(
        rows,
        features=Features(
            {
                "image_id": Value("string"),
                "question_id": Value("int32"),
                "question": Value("string"),
                "image": Image(),
                "answers": Sequence(Value("string")),
            }
        ),
    ).save_to_disk(str(out / "textvqa"))
    rows = [
        {
            "image": _image(i),
            "text": "circles",
            "question": "How many circles are there in the image?",
            "number": i % 4 + 2,
        }
        for i in range(n)
    ]
    Dataset.from_list(
        rows,
        features=Features(
            {
                "image": Image(),
                "text": Value("string"),
                "question": Value("string"),
                "number": Value("int64"),
            }
        ),
    ).save_to_disk(str(out / "countbench"))
    rows = [
        {"image": _image(i), "query": "What percentage is shown?", "label": ["12.5"], "human_or_machine": i % 2}
        for i in range(2 * n)
    ]
    Dataset.from_list(
        rows,
        features=Features(
            {
                "image": Image(),
                "query": Value("string"),
                "label": Sequence(Value("string")),
                "human_or_machine": ClassLabel(names=["human", "machine"]),
            }
        ),
    ).save_to_disk(str(out / "chartqa"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    print(f"[fake_wherewhat] {build(Path(a.out), a.n)}: {a.n} items per dataset")


if __name__ == "__main__":
    main()
