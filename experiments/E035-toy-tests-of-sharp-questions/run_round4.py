"""Round 4: python run_round4.py <first|last> <seed>. Is it naming or dependence? Writes results/round4/<where>-<seed>.json.

Four questions about the same kind of image, always eight look-ups to write and eight question slots:
  list   eight cells are named, write the value of each        (named, independent)
  bare   the start of a chain of eight, seven empty slots       (not named, dependent)
  named  the start, then the other seven cells of the chain in scrambled order   (named, dependent)
  decoy  the start, then seven cells that the chain never visits                 (other cells named, dependent)
A marker tells a list from a chain. It stands before the slots ("first") or after them ("last")."""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from toy import Toy, rule
from torch import nn

HERE = Path(__file__).resolve().parent
N, K = 20, 8
ARMS = ("list", "bare", "named", "decoy")
EMPTY, LIST, CHAIN = N, N + 1, N + 2


def batch(b, arm, where, gen):
    order = torch.rand(b, N, generator=gen).argsort(1)
    f = torch.randint(N, (b, N), generator=gen)
    if arm == "list":
        slots = order[:, :K]
        ans = f.gather(1, slots)
    else:
        path = order[:, : K + 1]  # nine different cells, so the chain never repeats
        f = f.scatter_(1, path[:, :-1], path[:, 1:])
        start, ans = path[:, :1], path[:, 1:]
        mix = torch.rand(b, K - 1, generator=gen).argsort(1)
        rest = {"bare": torch.full((b, K - 1), EMPTY), "named": path[:, 1:K].gather(1, mix), "decoy": order[:, K + 1 : 2 * K]}[arm]
        slots = torch.cat([start, rest], 1)
    mark = torch.full((b, 1), LIST if arm == "list" else CHAIN)
    # The last prompt token writes the first answer, so with the marker first the prompt still ends in one shared token.
    end = torch.full((b, 1), EMPTY)
    return f, torch.cat([mark, slots, end] if where == "first" else [slots, end, mark], 1), ans


P = K + 2


def train(where, arms, seed, steps=4000, b=64, lr=3e-3):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    m = Toy(N, N + P + K)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    allowed = rule(N, P, K, False, "cpu")[:-1, :-1]
    for _ in range(steps):
        f, prompt, ans = (torch.cat(t) for t in zip(*[batch(b // len(arms), a, where, gen) for a in arms], strict=True))
        loss = F.cross_entropy(m(f, torch.cat([prompt, ans[:, :-1]], 1), allowed)[:, P - 1 :].flatten(0, 1), ans.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m


@torch.no_grad()
def per_link(m, arm, where, hidden, b=2000):
    """Right share of each answer in %, given the right answers before it, so that one miss does not spoil the next."""
    f, prompt, ans = batch(b, arm, where, torch.Generator().manual_seed(9))
    out = m(f, torch.cat([prompt, ans[:, :-1]], 1), rule(N, P, K, hidden, "cpu")[:-1, :-1])[:, P - 1 :]
    return [round(100 * x, 1) for x in (out.argmax(-1) == ans).float().mean(0).tolist()]


def main():
    where, seed = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(1)
    res = {}
    # "seen": the network was trained on all four questions. "unseen": it never saw a chain whose cells were mentioned.
    for name, arms in {"seen": ARMS, "unseen": ("list", "bare")}.items():
        m = train(where, arms, seed)
        res[name] = {a: {"visible": per_link(m, a, where, False), "hidden": per_link(m, a, where, True)} for a in ARMS}
    out = HERE / "results/round4"
    out.mkdir(exist_ok=True)
    (out / f"{where}-{seed}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
