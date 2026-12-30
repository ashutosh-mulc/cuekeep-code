"""E036: how many look-ups survive when the image is hidden, in one forced pass per question and access level.

The prompt is followed by the right answer lines "Box B -> K", and the model's choice is read at each value, given the
right lines before it. So one miss does not spoil the next look-up, and a dependent look-up fails only when the value
itself is out of reach.

Access levels, from the most to the least. In all of them the image tokens see each other as usual.
    visible   nothing is hidden
    hidden    the image is hidden from the last prompt token and every generated token, as in E028's img0
    tail      hidden from the prompt's last sentence on too. Up to there list and chain are the same tokens, so what
              list still knows here is stored in tokens that chain has as well
    never     hidden from every token after the image. What is still right here is guessing"""

from __future__ import annotations

from typing import Any

import torch

from ..conditions.masking import RegionMask
from ..data.lookups import NAMES, QUESTIONS, ask, draw
from .teacher_forced import final_hidden, tf_kwargs

ACCESS = {
    "list": ("visible", "hidden", "tail", "never"),
    "chain": ("visible", "hidden", "tail", "never"),
    "bare": ("visible", "hidden", "never"),
    "all": ("visible", "hidden", "never"),
}


class HideFromRow(RegionMask):
    """Hide the whole image, in every layer, from every row at or after `row` (a position in the prompt or later)."""

    name = "hide_from_row"

    def __init__(self, visual: tuple[int, int], prompt_len: int, row: int):
        if row < visual[1]:
            raise ValueError(f"row {row} lies before the end of the image ({visual[1]})")
        super().__init__(visual, prompt_len, range(*visual), 0)
        self.row_from = int(row)


def answer_ids(tokenizer, links, opening: str = "") -> tuple[list[int], list[int]]:
    """The token ids of the right answer lines, and the index of each value among them. `opening` goes first (GLM's
    <think>, which its chat template leaves to the model)."""
    ids: list[int] = tokenizer.encode(opening, add_special_tokens=False) if opening else []
    at = []
    for box, value, _ in links:
        line = tokenizer.encode(f"Box {box} -> {value}\n", add_special_tokens=False)
        where = [i for i, t in enumerate(line) if tokenizer.decode([t]) == f" {value}"]
        if not where or len(line) != 5:
            raise ValueError(f"unexpected tokens for the line of box {box}: {[tokenizer.decode([t]) for t in line]}")
        at.append(len(ids) + where[-1])
        ids += line
    return ids, at


def letter_ids(tokenizer) -> list[int]:
    """The single token of each letter as it stands after the arrow."""
    out = [tokenizer.encode(f" {c}", add_special_tokens=False) for c in NAMES]
    if any(len(x) != 1 for x in out):
        raise ValueError("a letter is not a single token for this tokenizer")
    return [x[0] for x in out]


def shared_length(a: torch.Tensor, b: torch.Tensor) -> int:
    """How many tokens two prompts have in common at their start."""
    n = min(a.shape[-1], b.shape[-1])
    diff = (a[0, :n] != b[0, :n]).nonzero()
    return int(diff[0]) if len(diff) else n


@torch.no_grad()
def measure_picture(adapter, pic: dict[str, Any], opening: str = "", cell: tuple[int, int] = (192, 128)) -> dict[str, Any]:
    """Every question about one picture at every access level. Returns the row to store."""
    tok, model = adapter.processor.tokenizer, adapter.model
    letters = letter_ids(tok)
    img = draw(pic, cell=cell)
    asked = {q: ask(pic, q) for q in QUESTIONS}
    inputs = {q: adapter.build_inputs(img, asked[q]["text"]) for q in QUESTIONS}
    split = shared_length(inputs["list"]["input_ids"], inputs["chain"]["input_ids"])
    row: dict[str, Any] = {"id": f"lookups-{pic['seed']}", "seed": pic["seed"], "questions": {}}
    for q in QUESTIONS:
        links, x = asked[q]["links"], inputs[q]
        (span,) = adapter.visual_spans(x)
        prompt = int(x["input_ids"].shape[1])
        if not span.end < split < prompt:
            raise RuntimeError(f"the shared part ends at {split}, outside the question ({span.end} to {prompt})")
        ids, at = answer_ids(tok, links, opening)
        kw = tf_kwargs(x, ids)
        gold = torch.tensor([letters[NAMES.index(v)] for _, v, _ in links])
        first_hidden = {"hidden": prompt - 1, "tail": split, "never": span.end}
        res = {}
        for access in ACCESS[q]:
            policy = None if access == "visible" else HideFromRow((span.start, span.end), prompt, first_hidden[access])
            h = final_hidden(model, kw, prompt, len(ids), policy)
            logits = model.lm_head(h[at]).float().cpu()
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"{q}, {access}: the logits are not finite")
            res[access] = {
                "said": "".join(NAMES[i] for i in logits[:, letters].argmax(-1).tolist()),
                "right_free": (logits.argmax(-1) == gold).int().tolist(),  # among all tokens, not only letters
                "logp": [round(v, 3) for v in logits.log_softmax(-1).gather(1, gold[:, None])[:, 0].tolist()],
            }
        row["questions"][q] = {
            "boxes": "".join(b for b, _, _ in links),
            "gold": "".join(v for _, v, _ in links),
            "mentioned": [int(m) for _, _, m in links],
            "access": res,
        }
    right = [sum(a == b for a, b in zip(r["access"]["visible"]["said"], r["gold"])) for r in row["questions"].values()]
    row.update(prompt_tokens=prompt, image_tokens=span.num_tokens, visible_right=sum(right))  # of 32
    return row
