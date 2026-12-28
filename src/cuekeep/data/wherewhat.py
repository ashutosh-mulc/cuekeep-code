"""The four datasets of the "where vs what" experiments (E016 to E020), two task types by two kinds of answer.

                perception only                  perception and reasoning
    where       W1 refcoco: one box              W2 countbench: an exact count (2 to 10)
    what        R1 textvqa: a short answer       R2 chartqa: a value read from a chart

Sources (checked 2026-12-17, revisions pinned in the configs):
    refcoco     lmms-lab-encoder/RefCOCO, split val. One object per row. The first referring expression is
                used. bbox is COCO [x, y, w, h] in pixels, and the image has no box drawn on it.
    textvqa     lmms-lab-encoder/textvqa, split validation, 10 reference answers per row.
    countbench  vikhyatk/CountBenchQA, split test.
    chartqa     HuggingFaceM4/ChartQA, split test, human written questions only.

Items are a fixed seeded sample: the rows are shuffled with `seed` and the first n taken, so a 100 item
sample is the start of a 300 item one. Every condition of every gate runs the same items in the same order.
The prompts follow common evaluation prompts and a config can replace them. from_disk reads saved copies
(used by the dry run)."""

from __future__ import annotations

from typing import Any

DATASETS = ("refcoco", "textvqa", "countbench", "chartqa")
CELLS = {"refcoco": "W1", "countbench": "W2", "textvqa": "R1", "chartqa": "R2"}

DEFAULTS: dict[str, dict[str, Any]] = {
    "refcoco": {
        "hf_id": "lmms-lab-encoder/RefCOCO",
        "split": "val",
        "prompt": 'Locate "{expr}" in the image, output its bbox coordinates using JSON format.',
    },
    "textvqa": {
        "hf_id": "lmms-lab-encoder/textvqa",
        "split": "validation",
        "prompt": "{question}\nAnswer the question using a single word or phrase.",
    },
    "countbench": {
        "hf_id": "vikhyatk/CountBenchQA",
        "split": "test",
        "prompt": "{question}\nAnswer with a single number.",
    },
    "chartqa": {
        "hf_id": "HuggingFaceM4/ChartQA",
        "split": "test",
        "human_only": True,
        "prompt": "{question}\nAnswer the question using a single word or phrase.",
    },
}


def sample_indices(n_rows: int, n: int, seed: int = 0, eligible=None) -> list[int]:
    """The first `n` of a seeded permutation of the eligible row indices (nested: n=100 ⊂ n=300)."""
    import numpy as np

    pool = np.arange(n_rows) if eligible is None else np.asarray(list(eligible), dtype=int)
    order = np.random.default_rng(int(seed)).permutation(len(pool))
    if n > len(pool):
        raise ValueError(f"asked for {n} items but only {len(pool)} rows are eligible")
    return [int(pool[i]) for i in order[:n]]


def _open(cfg: dict[str, Any]):
    """Open a dataset from disk, or download from the hub only the files of the configured split."""
    if cfg.get("from_disk"):
        from datasets import load_from_disk

        return load_from_disk(str(cfg["from_disk"]))
    from datasets import load_dataset

    split = cfg["split"]
    # Only the split's own parquet files (all four repos keep them as data/<split>-*.parquet), so TextVQA's
    # 5.9 GB train split, for example, is not downloaded.
    files = cfg.get("data_files", "data/{split}-*.parquet").format(split=split)
    return load_dataset(cfg["hf_id"], data_files={split: files}, split=split, revision=cfg.get("revision"))


def _clip_box(xywh, W: int, H: int) -> list[float]:
    x, y, w, h = (float(v) for v in xywh)
    x0, y0 = min(max(x, 0.0), W - 1e-3), min(max(y, 0.0), H - 1e-3)
    return [x0, y0, min(max(x + w, x0 + 1e-3), float(W)), min(max(y + h, y0 + 1e-3), float(H))]


def _item(name: str, cfg: dict[str, Any], row: dict[str, Any], idx: int) -> dict[str, Any]:
    """One dataset row as an item with its prompt, gold answer and the fields that go into the results."""
    image = row["image"].convert("RGB")
    W, H = image.size
    prompt = cfg["prompt"]
    it: dict[str, Any] = {"image": image, "row_extra": {"dataset": name, "cell": CELLS[name], "row": idx}}
    if name == "refcoco":
        expr = str(row["answer"][0]).strip()
        box = _clip_box(row["bbox"], W, H)
        it.update(
            id=f"refcoco-{idx}",
            question=prompt.format(expr=expr),
            answer=box,
            region={"bbox": box, "img_size": [W, H]},
            meta={"expr": expr, "img_size": [W, H], "question_id": str(row.get("question_id"))},
        )
        it["row_extra"]["gt_box_rel"] = [
            round(box[0] * 1000 / W, 1),
            round(box[1] * 1000 / H, 1),
            round(box[2] * 1000 / W, 1),
            round(box[3] * 1000 / H, 1),
        ]
    elif name == "textvqa":
        it.update(
            id=f"textvqa-{idx}",
            question=prompt.format(question=row["question"].strip()),
            answer=[str(a) for a in row["answers"]],
            meta={"question_id": str(row.get("question_id"))},
        )
    elif name == "countbench":
        it.update(
            id=f"countbench-{idx}",
            question=prompt.format(question=row["question"].strip()),
            answer=int(row["number"]),
            meta={},
        )
    elif name == "chartqa":
        label = row["label"]
        gold = str(label[0] if isinstance(label, (list, tuple)) else label).strip()
        it.update(id=f"chartqa-{idx}", question=prompt.format(question=row["query"].strip()), answer=gold, meta={})
    else:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return it


def load_wherewhat(name: str, cfg: dict[str, Any], ds=None) -> list[dict[str, Any]]:
    """The seeded sample of dataset `name` as runner items (id, image, question, answer, row_extra, ...).
    `cfg`: the config's `datasets.<name>` block (n, seed, hf_id, split, revision, from_disk, prompt)."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    cfg = {**DEFAULTS[name], **(cfg or {})}
    ds = _open(cfg) if ds is None else ds
    eligible = None
    if name == "chartqa" and cfg.get("human_only", True):
        feat = ds.features["human_or_machine"]
        human = feat.str2int("human") if hasattr(feat, "str2int") else 0  # ClassLabel names: human, machine
        eligible = [i for i, v in enumerate(ds["human_or_machine"]) if v == human]
    idx = sample_indices(len(ds), int(cfg.get("n", 100)), int(cfg.get("seed", 0)), eligible)
    items = [_item(name, cfg, ds[i], i) for i in idx]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: the sample has duplicate ids")
    return items
