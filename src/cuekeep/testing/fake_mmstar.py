"""A tiny fake MMStar for dry runs, with the real columns. The answers mean nothing to the tiny random model.

python -m cuekeep.testing.fake_mmstar <out_dir> [--n 4]"""

from __future__ import annotations

import argparse
from pathlib import Path

from .fake_wherewhat import _image


def build(out: Path, n: int = 4) -> Path:
    """Save a small made up MMStar to `out`."""
    from datasets import Dataset, Features, Image, Value

    rows = [
        {
            "index": i,
            "question": f"How many circles are shown?\nOptions: A: {i % 4 + 2}, B: 7, C: 8, D: 9",
            "image": _image(i),
            "answer": "A",
            "category": "fine-grained perception",
            "l2_category": "object counting",
        }
        for i in range(n)
    ]
    feats = Features(
        {
            "index": Value("int64"),
            "question": Value("string"),
            "image": Image(),
            "answer": Value("string"),
            "category": Value("string"),
            "l2_category": Value("string"),
        }
    )
    Dataset.from_list(rows, features=feats).save_to_disk(str(out))
    return Path(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    print(f"[fake_mmstar] {build(Path(a.out), a.n)}: {a.n} questions")


if __name__ == "__main__":
    main()
