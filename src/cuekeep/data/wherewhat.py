"""The four datasets of the "where vs what" gates (E016–E020, G17–G21): a 2 × 2 of task families.

            perception only                          perception + reasoning
  where     W1 refcoco     RefCOCO val, one box      W2 countbench  CountBenchQA, an exact count
  what      R1 textvqa     TextVQA val, a short      R2 chartqa     ChartQA test, human split, a value read
                           answer (10 references)                   off the chart (relaxed 5 %)

Sources (checked 2026-12-17 on the Hugging Face datasets server; revisions pinned in the configs):
  refcoco     lmms-lab-encoder/RefCOCO (was lmms-lab/RefCOCO), split val, 8,811 rows: one object per row,
              `answer` = its referring expressions (the first one is used, as lmms-eval's REC task does),
              `bbox` = COCO [x, y, w, h] in pixels, `image` = the plain COCO image (no drawn region).
  textvqa     lmms-lab-encoder/textvqa (was lmms-lab/textvqa), split validation, 5,000 rows, `answers` = 10.
  countbench  vikhyatk/CountBenchQA, split test, 491 rows, images stored in the dataset (none missing),
              `number` = 2–10.
  chartqa     HuggingFaceM4/ChartQA, split test, 2,500 rows; `human_or_machine` = human keeps the 1,250
              human-written questions; `label` = [answer].

Item ids are `<dataset>-<row index>`. Items are a fixed seeded sample: the eligible rows are permuted with `seed` and the first `n` are taken, so a
100-item gate sample is the prefix of a 300-item confirmation sample. Every condition of every gate runs the
same items in the same order.

Prompts follow the usual evaluation prompts: lmms-eval's "Answer the question using a single word or phrase."
for TextVQA and ChartQA, and the Qwen3-VL grounding cookbook's single-object prompt ("Locate ..., output its
bbox coordinates using JSON format.") for RefCOCO. A config can replace any of them (`prompt`).

`from_disk` loads a `datasets.save_to_disk` folder instead of the Hub (the dry run's fake datasets,
cuekeep.testing.fake_wherewhat).
"""
from __future__ import annotations

from typing import Any, Dict, List

DATASETS = ("refcoco", "textvqa", "countbench", "chartqa")
CELLS = {"refcoco": "W1", "countbench": "W2", "textvqa": "R1", "chartqa": "R2"}

DEFAULTS: Dict[str, Dict[str, Any]] = {
    "refcoco": {"hf_id": "lmms-lab-encoder/RefCOCO", "split": "val",
                "prompt": 'Locate "{expr}" in the image, output its bbox coordinates using JSON format.'},
    "textvqa": {"hf_id": "lmms-lab-encoder/textvqa", "split": "validation",
                "prompt": "{question}\nAnswer the question using a single word or phrase."},
    "countbench": {"hf_id": "vikhyatk/CountBenchQA", "split": "test",
                   "prompt": "{question}\nAnswer with a single number."},
    "chartqa": {"hf_id": "HuggingFaceM4/ChartQA", "split": "test", "human_only": True,
                "prompt": "{question}\nAnswer the question using a single word or phrase."},
}


def sample_indices(n_rows: int, n: int, seed: int = 0, eligible=None) -> List[int]:
    """The first `n` of a seeded permutation of the eligible row indices (nested: n=100 ⊂ n=300)."""
    import numpy as np
    pool = np.arange(n_rows) if eligible is None else np.asarray(list(eligible), dtype=int)
    order = np.random.default_rng(int(seed)).permutation(len(pool))
    if n > len(pool):
        raise ValueError(f"asked for {n} items but only {len(pool)} rows are eligible")
    return [int(pool[i]) for i in order[:n]]


def _open(cfg: Dict[str, Any]):
    if cfg.get("from_disk"):
        from datasets import load_from_disk
        return load_from_disk(str(cfg["from_disk"]))
    from datasets import load_dataset
    split = cfg["split"]
    # Only the split's own parquet files (all four repos keep them as data/<split>-*.parquet), so TextVQA's
    # 5.9 GB train split, for example, is not downloaded.
    files = cfg.get("data_files", "data/{split}-*.parquet").format(split=split)
    return load_dataset(cfg["hf_id"], data_files={split: files}, split=split, revision=cfg.get("revision"))


def _clip_box(xywh, W: int, H: int) -> List[float]:
    x, y, w, h = (float(v) for v in xywh)
    x0, y0 = min(max(x, 0.0), W - 1e-3), min(max(y, 0.0), H - 1e-3)
    return [x0, y0, min(max(x + w, x0 + 1e-3), float(W)), min(max(y + h, y0 + 1e-3), float(H))]


def _item(name: str, cfg: Dict[str, Any], row: Dict[str, Any], idx: int) -> Dict[str, Any]:
    image = row["image"].convert("RGB")
    W, H = image.size
    prompt = cfg["prompt"]
    it: Dict[str, Any] = {"image": image, "row_extra": {"dataset": name, "cell": CELLS[name], "row": idx}}
    if name == "refcoco":
        expr = str(row["answer"][0]).strip()
        box = _clip_box(row["bbox"], W, H)
        it.update(id=f"refcoco-{idx}", question=prompt.format(expr=expr), answer=box,
                  region={"bbox": box, "img_size": [W, H]},
                  meta={"expr": expr, "img_size": [W, H], "question_id": str(row.get("question_id"))})
        it["row_extra"]["gt_box_rel"] = [round(box[0] * 1000 / W, 1), round(box[1] * 1000 / H, 1),
                                         round(box[2] * 1000 / W, 1), round(box[3] * 1000 / H, 1)]
    elif name == "textvqa":
        it.update(id=f"textvqa-{idx}", question=prompt.format(question=row["question"].strip()),
                  answer=[str(a) for a in row["answers"]], meta={"question_id": str(row.get("question_id"))})
    elif name == "countbench":
        it.update(id=f"countbench-{idx}", question=prompt.format(question=row["question"].strip()),
                  answer=int(row["number"]), meta={})
    elif name == "chartqa":
        label = row["label"]
        gold = str(label[0] if isinstance(label, (list, tuple)) else label).strip()
        it.update(id=f"chartqa-{idx}", question=prompt.format(question=row["query"].strip()), answer=gold, meta={})
    else:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return it


def load_wherewhat(name: str, cfg: Dict[str, Any], ds=None) -> List[Dict[str, Any]]:
    """The seeded sample of dataset `name` as runner items (id, image, question, answer, row_extra, ...).
    `cfg`: the config's `datasets.<name>` block (n, seed, hf_id, split, revision, from_disk, prompt)."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    cfg = {**DEFAULTS[name], **(cfg or {})}
    ds = _open(cfg) if ds is None else ds
    eligible = None
    if name == "chartqa" and cfg.get("human_only", True):
        feat = ds.features["human_or_machine"]
        human = feat.str2int("human") if hasattr(feat, "str2int") else 0      # ClassLabel names: human, machine
        eligible = [i for i, v in enumerate(ds["human_or_machine"]) if v == human]
    idx = sample_indices(len(ds), int(cfg.get("n", 100)), int(cfg.get("seed", 0)), eligible)
    items = [_item(name, cfg, ds[i], i) for i in idx]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: the sample has duplicate ids")
    return items
