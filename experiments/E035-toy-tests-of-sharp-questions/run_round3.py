"""Round 3: python run_round3.py <cell> <seed>. Cells: law, look, back, grown. Writes results/round3/<cell>-<seed>.json."""

import json
import sys
from pathlib import Path

import torch
from toy import batch, free_run, rule, train

HERE = Path(__file__).resolve().parent
# Eight chains of one look-up use 16 different cells, so the image has 20 cells here and some are never needed.
N, K = 20, 8


def law(seed):
    tasks = [f"chains-{w}" for w in (8, 4, 2, 1)]
    m = train(N, K, "+".join(tasks), False, seed=seed, steps=4000, b=64)
    out = {}
    for t in tasks:
        d = K // int(t.split("-")[1])
        full, hid = free_run(m, N, K, t, False, b=2000), free_run(m, N, K, t, True, b=2000)
        later = [x for j, x in enumerate(hid) if j % d]
        out[t] = {"full": full, "hidden suddenly": hid, "right share hidden %": 100 * sum(hid) / K, "w / 8 plus guessing %": 100 * (1 / d + (1 - 1 / d) / N),
                  "first links %": 100 * sum(hid[::d]) / (K // d), "later links %": 100 * sum(later) / len(later) if later else None}  # fmt: skip
    return out


def attention(seed, task):
    n, k = 24, 16
    m = train(n, k, task, False, seed=seed, steps=2500, slots_n=1, image="path")
    f, prompt, ans = batch(500, n, k, task, 0, torch.Generator().manual_seed(9), 1, "path")
    s = n + 2 + k - 1
    allowed = rule(n, 2, k, False, "cpu")[:s, :s]
    text = torch.cat([prompt, ans[:, :-1]], 1)
    with torch.no_grad():
        logits, att = m(f, text, allowed, want_attention=True)
        cut = allowed.clone()
        cut[n + 1 + k // 2 :, :n] = False  # every row that writes an answer of the second half
        logits_cut = m(f, text, cut)
    right = lambda x: (x[:, 1:].argmax(-1) == ans).float().mean(0)
    by_layer = att[..., n + 1 :, :n].sum(-1).mean((0, 2))
    mass = by_layer.mean(0)
    return {"acc": right(logits).tolist(), "acc second half, image hidden there": right(logits_cut)[k // 2 :].tolist(), "mass": mass.tolist(),
            "mean attention second half": mass[k // 2 :].mean().item(), "by layer, second half": by_layer[:, k // 2 :].mean(1).tolist()}  # fmt: skip


def main():
    cell, seed = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(1)
    if cell == "law":
        out = law(seed)
    elif cell == "grown":
        m = train(16, K, "serial", True, seed=seed, steps=2500, image="path")
        out = {"trained hidden, serial": free_run(m, 16, K, "serial", True, image="path", b=2000)}
    else:
        out = attention(seed, "serial" if cell == "look" else "back")
    (HERE / "results/round3").mkdir(exist_ok=True)
    (HERE / f"results/round3/{cell}-{seed}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
