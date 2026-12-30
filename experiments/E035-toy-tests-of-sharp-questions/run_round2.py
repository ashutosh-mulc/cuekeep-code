"""Round 2: python run_round2.py <cell> <seed> <folder with the models>. Cells: visible, carry-<m>, look, stop, eliminate, cues."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from run_round1 import ROOT, K, N, oracle_keep
from toy import Toy, batch, free_run, rule, train

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def cut(model, task, image, mode, b=1000):
    """The model reads the right answers so far. mode "needed": each generated token loses only the cell it needs. "only": it sees
    only that cell. Also gives the attention on the needed cell against the mean of the others, without any cut."""
    f, prompt, ans = batch(b, N, K, task, 0, torch.Generator().manual_seed(9), image=image)
    p, s = prompt.shape[1], N + prompt.shape[1] + K - 1
    allowed = rule(N, p, K, False, "cpu")[:s, :s][None].repeat(b, 1, 1)
    need = torch.cat([prompt[:, :1], ans[:, :-1]], 1) if task == "serial" else prompt[:, :K]
    text = torch.cat([prompt, ans[:, :-1]], 1)
    _, att = model(f, text, allowed, want_attention=True)
    a = att[..., N + p :, :N].mean((1, 2))  # item, step 2 to K, cell
    on = a.gather(2, need[:, 1:, None]).mean().item()
    off = ((a.sum(-1).mean().item()) - on) / (N - 1)
    r = torch.arange(b)
    for j in range(1, K):
        row = N + p + j - 1
        if mode == "only":
            allowed[:, row, :N] = False
        allowed[r, row, need[:, j]] = mode == "only"
    acc = (model(f, text, allowed)[:, p - 1 :].argmax(-1) == ans).float().mean(0).tolist()
    return {"acc": acc, "attention on needed cell / mean other cell": on / off}


def attention(seed, task):
    """U4: 16 steps after a prompt of two tokens. task "serial" looks at every step, "stop" only in the first half."""
    n, k = 24, 16
    m = train(n, k, task, False, seed=seed, steps=2500, slots_n=1, image="path")
    f, prompt, ans = batch(500, n, k, task, 0, torch.Generator().manual_seed(9), 1, "path")
    s = n + 2 + k - 1
    with torch.no_grad():
        logits, att = m(f, torch.cat([prompt, ans[:, :-1]], 1), rule(n, 2, k, False, "cpu")[:s, :s], want_attention=True)
    mass = att[..., n + 1 :, :n].sum(-1).mean((0, 1, 2))
    odds = mass / (1 - mass) * torch.arange(2, 2 + k) / n
    acc = (logits[:, 1:].argmax(-1) == ans).float().mean(0)
    q = k // 4
    fall = lambda v: 100 * (1 - v[-q:].mean() / v[:q].mean()).item()
    return {"acc": acc.tolist(), "mass": mass.tolist(), "fall of attention %": fall(mass), "fall of deflated value %": fall(odds)}


def cues():
    """U5: each box's own share of the shift that reading the packed ids literally would give."""
    e17 = ROOT / "runs/E017-where-what-h1-split/t-refcoco-fastv/steps.jsonl.gz"
    kept = {r["id"]: r["kept"] for r in map(json.loads, gzip.open(e17, "rt"))}
    run = ROOT / "runs/E027-position-ids-after-fastv-original-vs-renumbered"
    rows = {c: {r["id"]: r for r in map(json.loads, open(run / f"qt-refcoco-{c}" / "results.jsonl"))} for c in ("orig", "grid", "orig-rerun")}
    out, noise = [], []
    for i, o in rows["orig"].items():
        g, again = rows["grid"][i], rows["orig-rerun"][i]
        if not (o["correct"] and o["box_rel"] and g["box_rel"]):
            continue
        h, w = o["grid"]
        b = o["box_rel"]
        use = {}
        for t in kept[i]:
            if b[1] <= (t // w + 0.5) / h * 1000 <= b[3]:
                use.setdefault(t // w, []).append(t % w)
        if not use:
            continue
        mid = (b[0] + b[2]) / 2
        said = np.median([np.interp(mid / 1000 * w, [*sorted(c), w], np.arange(len(c) + 1)) for c in use.values()]) / w * 1000
        expected = said - mid
        if abs(expected) >= 100:  # a tenth of the image, so that the ratio means something
            out.append(((g["box_rel"][0] + g["box_rel"][2]) / 2 - mid) / expected)
            if again["box_rel"]:
                noise.append(((again["box_rel"][0] + again["box_rel"][2]) / 2 - mid) / expected)
    r = np.array(out)
    hist = np.histogram(np.clip(r, -0.99, 1.99), bins=np.arange(-1, 2.01, 0.2))
    return {"n": len(r), "median": float(np.median(r)), "within 0.2 of 0 %": 100 * float((abs(r) < 0.2).mean()), "within 0.2 of 1 %": 100 * float((abs(r - 1) < 0.2).mean()),
            "between %": 100 * float(((r >= 0.2) & (r <= 0.8)).mean()), "outside %": 100 * float(((r <= -0.2) | (r >= 1.2)).mean()),
            "bins": [round(float(x), 1) for x in hist[1]], "count": hist[0].tolist(), "rerun within 0.2 of 0 %": 100 * float((abs(np.array(noise)) < 0.2).mean())}  # fmt: skip


def main():
    cell, seed, folder = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    torch.set_num_threads(1)
    if cell == "cues":
        out = cues()
    elif cell == "eliminate":
        m = Toy(N, N + 2 * K + 1)
        m.load_state_dict(torch.load(folder / f"visible-{seed}.pt"))
        out = {t: {c: cut(m, t, "cycle", c) for c in ("needed", "only")} for t in ("serial", "parallel")}
    elif cell in ("look", "stop"):
        out = attention(seed, "serial" if cell == "look" else "stop")
    elif cell.startswith("carry"):
        fill = int(cell.split("-")[1])
        m = train(N, K, "serial", True, fill=fill, seed=seed, steps=2500, slots_n=1, image="path")
        out = {"serial": {"own": free_run(m, N, K, "serial", True, fill, slots_n=1, image="path")}}
    else:
        m = train(N, K, "both", False, seed=seed, steps=2500, image="path")
        torch.save(m.state_dict(), folder / f"path-visible-{seed}.pt")
        out = {}
        for t in ("serial", "parallel"):
            o = out[t] = {"own": free_run(m, N, K, t, False, image="path"), "hidden suddenly": free_run(m, N, K, t, True, image="path")}
            o["kept 4 of 16, chosen once"] = free_run(m, N, K, t, False, keep=oracle_keep(4), image="path")
            o["only the needed cell"], o["all but the needed cell"] = cut(m, t, "path", "only"), cut(m, t, "path", "needed")
        done = 0
        for more in (100, 100, 200, 600):  # recovery: go on training with the image hidden
            m = train(N, K, "both", True, seed=seed + 50 + done, steps=more, start=m, image="path", lr=1e-3)
            done += more
            for t in ("serial", "parallel"):
                out[t][f"after {done} steps hidden"] = free_run(m, N, K, t, True, image="path")
    (HERE / "results/round2").mkdir(exist_ok=True)
    (HERE / f"results/round2/{cell}-{seed}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
