"""A small transformer that reads an image of N cells, then a question, then writes its answers.

Cell i of the image shows f(i), where f is one random cycle through N values. The parallel task asks for f(q1) to f(qk).
The serial task asks for f(s), f(f(s)) and so on. "hidden" cuts the attention from every generated token to the image."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class Toy(nn.Module):
    def __init__(self, n, length, d=64, heads=4, layers=4, pos_scale=0.5):
        super().__init__()
        self.n, self.h = n, heads
        # A cell shows its own name in the first half of its vector and its value in the second half. A text token shows the
        # same code of its value in both halves, so a look-up is a match between two halves.
        self.code = nn.Embedding(n + 3, d // 2)  # the values, then HOP, FILL and GO
        self.pos = nn.Parameter(torch.randn(length, d) * pos_scale)
        self.blocks = nn.ModuleList(
            nn.ModuleDict({"n1": nn.LayerNorm(d), "qkv": nn.Linear(d, 3 * d), "out": nn.Linear(d, d), "n2": nn.LayerNorm(d),
                           "mlp": nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))})
            for _ in range(layers)
        )  # fmt: skip
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, n)

    def forward(self, image, text, allowed, want_attention=False):
        """image: [B, N] values. text: [B, S] token ids. allowed: [S+N, S+N] or [B, S+N, S+N], True where attention may go."""
        names = self.code.weight[: self.n].expand(image.shape[0], -1, -1)
        t = self.code(text)
        x = torch.cat([torch.cat([names, self.code(image)], -1), torch.cat([t, t], -1)], 1)
        b, s, d = x.shape
        x = x + self.pos[:s]
        mask = allowed[None, None] if allowed.ndim == 2 else allowed[:, None]
        seen = []
        for m in self.blocks:
            q, k, v = m["qkv"](m["n1"](x)).view(b, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            if want_attention:
                a = (q @ k.transpose(-1, -2) / math.sqrt(d // self.h)).masked_fill(~mask, float("-inf")).softmax(-1)
                seen.append(a)
                y = a @ v
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + m["out"](y.transpose(1, 2).reshape(b, s, d))
            x = x + m["mlp"](m["n2"](x))
        logits = self.head(self.norm(x[:, self.n :]))
        return (logits, torch.stack(seen, 1)) if want_attention else logits


def cycles(b, n, gen):
    """b random functions that are one cycle through all n values."""
    order = torch.rand(b, n, generator=gen).argsort(1)
    f = torch.empty(b, n, dtype=torch.long)
    return f.scatter_(1, order, order.roll(-1, 1))


def paths(b, n, k, gen):
    """b images with random values, except that one path of k look-ups never repeats a value. Also returns where it starts."""
    order = torch.rand(b, n, generator=gen).argsort(1)[:, : k + 1]
    f = torch.randint(n, (b, n), generator=gen)
    return f.scatter_(1, order[:, :-1], order[:, 1:]), order[:, :1]


def batch(b, n, k, task, fill, gen, slots_n=None, image="cycle"):
    """image, prompt text and answers. The prompt is k question slots, `fill` empty tokens and GO. The image is one cycle, where
    every value occurs once, or "path", where values repeat. The task "stop" looks up k // 2 answers and then repeats them."""
    f, start = (cycles(b, n, gen), None) if image == "cycle" else paths(b, n, k, gen)
    if task.startswith("chains"):  # chains-w: w chains of k // w dependent look-ups each, one after the other
        w = int(task.split("-")[1])
        d = k // w
        order = torch.rand(b, n, generator=gen).argsort(1)[:, : k + w].view(b, w, d + 1)
        f = torch.randint(n, (b, n), generator=gen)
        f = f.scatter_(1, order[:, :, :-1].flatten(1), order[:, :, 1:].flatten(1))
        slots = torch.cat([order[:, :, 0], torch.full((b, k - w), n)], 1)
        answers = order[:, :, 1:].flatten(1)
    elif task == "parallel":
        slots = torch.rand(b, n, generator=gen).argsort(1)[:, :k]
        answers = f.gather(1, slots)
    else:
        s = torch.randint(n, (b, 1), generator=gen) if start is None else start
        slots = torch.cat([s, torch.full((b, (slots_n or k) - 1), n)], 1)
        out, x = [], s
        for _ in range(k):
            x = f.gather(1, x)
            out.append(x)
        answers = torch.cat(out, 1)
        if task == "back":  # the first half again, backwards, down to the start
            answers = torch.cat([answers[:, : k // 2], answers[:, : k // 2 - 1].flip(1), s], 1)
        if task == "stop":
            answers = torch.cat([answers[:, : k // 2]] * 2, 1)
    prompt = torch.cat([slots, torch.full((b, fill), n + 2), torch.full((b, 1), n + 1)], 1)
    return f, prompt, answers


def rule(n, prompt_len, k, hidden, device):
    """Causal attention. With hidden, the generated tokens (those after GO) cannot see the image."""
    s = n + prompt_len + k
    a = torch.ones(s, s, dtype=torch.bool, device=device).tril()
    if hidden:
        a[n + prompt_len :, :n] = False
    return a


def train(n, k, task, hidden, fill=0, seed=0, steps=2500, b=64, device="cpu", layers=4, lr=3e-3, d=64, log=None, start=None, slots_n=None, image="cycle"):
    """task is "serial", "parallel" or "both" (half of each batch). start continues from a trained model."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    p = (slots_n or k) + fill + 1
    model = Toy(n, n + p + k, d=d, layers=layers).to(device)
    if start is not None:
        model.load_state_dict(start.state_dict())
    tasks = ("serial", "parallel") if task == "both" else tuple(task.split("+"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    allowed = rule(n, p, k, hidden, device)
    for i in range(steps):
        parts = [batch(b // len(tasks), n, k, t, fill, gen, slots_n, image) for t in tasks]
        f, prompt, ans = (torch.cat(t).to(device) for t in zip(*parts, strict=True))
        logits = model(f, torch.cat([prompt, ans[:, :-1]], 1), allowed[:-1, :-1])[:, p - 1 :]
        loss = F.cross_entropy(logits.flatten(0, 1), ans.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if log and (i + 1) % log == 0:
            print(f"{task} hidden={hidden} fill={fill} seed={seed} step {i + 1} loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def free_run(model, n, k, task, hidden, fill=0, b=1000, seed=9, device="cpu", keep=None, slots_n=None, image="cycle"):
    """Accuracy at each answer while the model writes freely. keep(f, prompt) may give the image cells that stay visible to
    every text token, as [B, N]."""
    f, prompt, ans = batch(b, n, k, task, fill, torch.Generator().manual_seed(seed), slots_n, image)
    p = prompt.shape[1]
    allowed = rule(n, p, k, hidden, device)
    if keep is not None:
        allowed = allowed[None].repeat(b, 1, 1)
        allowed[:, n:, :n] &= keep(f, prompt).to(device)[:, None, :]
    f, text, ans = f.to(device), prompt.to(device), ans.to(device)
    for j in range(k):
        s = n + p + j
        a = allowed[..., :s, :s]
        text = torch.cat([text, model(f, text, a)[:, -1].argmax(-1, keepdim=True)], 1)
    return (text[:, p:] == ans).float().mean(0).cpu().tolist()
