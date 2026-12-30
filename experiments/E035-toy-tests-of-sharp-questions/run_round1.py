"""Round 1: python run_round1.py <cell> <seed>. Cells: visible, hidden, fill, chain, boxes. Writes results/round1/<cell>-<seed>.json."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from toy import batch, free_run, rule, train

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
N, K = 16, 8


def oracle_keep(b_keep):
    """A perfect scorer that knows the question: the cells it names first, then random others, b_keep in all."""

    def keep(f, prompt):
        b, n = f.shape
        score = torch.rand(b, n, generator=torch.Generator().manual_seed(5))
        named = prompt[:, :K]
        for j in range(K):
            ok = named[:, j] < n
            score[ok, named[ok, j]] = 9.0 - 0.1 * j
        return torch.zeros(b, n, dtype=torch.bool).scatter_(1, score.topk(b_keep, 1).indices, True)

    return keep


@torch.no_grad()
def one_cell_per_step(model, task, b=1000):
    """The generated tokens see one cell each, the one that names the token just read. The prompt sees all cells."""
    f, prompt, ans = batch(b, N, K, task, 0, torch.Generator().manual_seed(9))
    p = prompt.shape[1]
    allowed = rule(N, p, K, False, "cpu")[None].repeat(b, 1, 1)
    queries = torch.cat([prompt[:, :1], ans[:, :-1]], 1) if task == "serial" else prompt[:, :K]
    for j in range(1, K):
        row = N + p + j - 1
        allowed[:, row, :N] = False
        allowed[torch.arange(b), row, queries[:, j]] = True
    logits = model(f, torch.cat([prompt, ans[:, :-1]], 1), allowed[:, :-1, :-1])[:, p - 1 :]
    return (logits.argmax(-1) == ans).float().mean(0).tolist()


def chain(seed):
    """T1: 24 look-ups after a prompt of two tokens."""
    n, k = 32, 24
    m = train(n, k, "serial", False, seed=seed, steps=1500, slots_n=1)
    f, prompt, ans = batch(200, n, k, "serial", 0, torch.Generator().manual_seed(9), 1)
    s = n + 2 + k - 1
    with torch.no_grad():
        logits, att = m(f, torch.cat([prompt, ans[:, :-1]], 1), rule(n, 2, k, False, "cpu")[:s, :s], want_attention=True)
    acc = (logits[:, 1:].argmax(-1) == ans).float().mean(0).tolist()
    mass = att[..., n + 1 :, :n].sum(-1)  # item, layer, head, step
    text = torch.arange(2, 2 + k).float()
    odds = mass.mean((0, 1, 2)) / (1 - mass.mean((0, 1, 2))) * text / n
    return {"acc": acc, "mass": mass.mean((0, 1, 2)).tolist(), "deflated": odds.tolist(), "mass_layer_head": mass.mean(0).tolist()}


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i) if i else 0.0


def unpack(box, kept, grid):
    """Undo renum_grid on a box in thousandths. A packed column c of a row stands for that row's c-th kept token. Each side is
    read as a place between packed columns and moved to the same place between the true columns, then the median over the rows the
    box covers is taken. The rows are left alone, because nearly every row keeps a token."""
    h, w = grid
    rows = {}
    for t in kept:
        rows.setdefault(t // w, []).append(t % w)
    lo, hi = int(box[1] / 1000 * h), int(np.ceil(box[3] / 1000 * h))
    use = [rows[r] for r in range(max(0, lo), min(h, max(hi, lo + 1))) if r in rows] or list(rows.values())
    out = []
    for x in (box[0], box[2]):
        c = x / 1000 * w
        out.append(float(np.median([np.interp(c, np.arange(len(r) + 1), [*r, w]) for r in use])) / w * 1000)
    return [out[0], box[1], out[1], box[3]]


def boxes():
    e17 = ROOT / "runs/E017-where-what-h1-split/t-refcoco-fastv/steps.jsonl.gz"
    kept = {r["id"]: r["kept"] for r in map(json.loads, gzip.open(e17, "rt"))}
    run = ROOT / "runs/E027-position-ids-after-fastv-original-vs-renumbered"
    rows = {c: {r["id"]: r for r in map(json.loads, open(run / f"qt-refcoco-{c}" / "results.jsonl"))} for c in ("orig", "grid")}
    hit = {"orig": 0, "grid": 0, "grid unpacked": 0, "orig unpacked (control)": 0}
    for i, r in rows["grid"].items():
        o = rows["orig"][i]
        for name, q in (("grid", r), ("orig", o)):
            if q["box_rel"]:
                hit[name] += iou(q["box_rel"], q["gt_box_rel"]) >= 0.5
                key = "grid unpacked" if name == "grid" else "orig unpacked (control)"
                hit[key] += iou(unpack(q["box_rel"], kept[i], q["grid"]), q["gt_box_rel"]) >= 0.5
    # The same steps on made up boxes with known truth: a reader that takes its x from the packed ids.
    toy = []
    for i, r in rows["grid"].items():
        h, w = r["grid"]
        g = r["gt_box_rel"]
        rr = [sorted(t % w for t in kept[i] if t // w == y) for y in range(int(g[1] / 1000 * h), max(int(g[1] / 1000 * h) + 1, int(np.ceil(g[3] / 1000 * h))))]
        rr = [x for x in rr if x]
        if rr:
            said = [float(np.median([np.interp(x / 1000 * w, [*c, w], np.arange(len(c) + 1)) for c in rr])) / w * 1000 for x in (g[0], g[2])]
            b = [said[0], g[1], said[1], g[3]]
            toy.append((iou(b, g) >= 0.5, iou(unpack(b, kept[i], r["grid"]), g) >= 0.5))
    return {"right of 100": {k: int(v) for k, v in hit.items()}, "toy reader": {"n": len(toy), "as written": sum(a for a, _ in toy), "unpacked": sum(b for _, b in toy)}}


def main():
    cell, seed = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(1)
    if cell == "boxes":
        out = boxes()
    elif cell == "chain":
        out = chain(seed)
    else:
        fill, hidden = (N if cell == "fill" else 0), cell != "visible"
        m = train(N, K, "both", hidden, fill=fill, seed=seed, steps=2000)
        out = {t: {"own": free_run(m, N, K, t, hidden, fill)} for t in ("serial", "parallel")}
        for t, o in out.items():
            if cell == "visible":
                o["hidden suddenly"] = free_run(m, N, K, t, True)
                o["kept 4 of 16, chosen once"] = free_run(m, N, K, t, False, keep=oracle_keep(4))
                o["one cell per step"] = one_cell_per_step(m, t)
        (HERE / "results/round1").mkdir(exist_ok=True)
        torch.save(m.state_dict(), Path(sys.argv[3]) / f"{cell}-{seed}.pt")
    (HERE / "results/round1").mkdir(exist_ok=True)
    (HERE / f"results/round1/{cell}-{seed}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
