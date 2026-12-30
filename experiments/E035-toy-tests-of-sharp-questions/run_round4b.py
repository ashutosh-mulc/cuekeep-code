"""Round 4b: python run_round4b.py <seed>. The same image and slots, asked as a chain or as a list. Writes results/round4/swap-<seed>.json."""

import json
import sys

import torch
from run_round4 import ARMS, HERE, K, LIST, N, P, batch, per_link, train
from toy import rule


@torch.no_grad()
def main():
    seed = int(sys.argv[1])
    torch.set_num_threads(1)
    with torch.enable_grad():
        m = train("last", ARMS, seed)
    out = {"chain, hidden": per_link(m, "named", "last", True)}
    f, prompt, _ = batch(2000, "named", "last", torch.Generator().manual_seed(9))
    ans = f.gather(1, prompt[:, :K])  # the value of each mentioned cell, in the order of the slots
    prompt = prompt.clone()
    prompt[:, -1] = LIST
    text = torch.cat([prompt, ans[:, :-1]], 1)
    for name, hidden in (("list on the same slots, visible", False), ("list on the same slots, hidden", True)):
        guess = m(f, text, rule(N, P, K, hidden, "cpu")[:-1, :-1])[:, P - 1 :].argmax(-1)
        out[name] = [round(100 * x, 1) for x in (guess == ans).float().mean(0).tolist()]
    (HERE / f"results/round4/swap-{seed}.json").write_text(json.dumps(out))


main()
