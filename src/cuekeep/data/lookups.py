"""Pictures of boxes that point to boxes, and questions that need eight look-ups in them (E036).

A picture shows N boxes in a grid at random places. Each box has a letter as its name and points to another letter, as in
"B -> K". One route of eight look-ups never visits a box twice. The other boxes point anywhere.

Every question about a picture needs exactly eight look-ups, and the answer is always written the same way, one line
"Box B -> K" per look-up. What changes is whether a look-up depends on the one before, and which boxes the prompt mentions:

    list    eight boxes are mentioned, and the values of those eight are asked      (independent, mentioned)
    chain   the same eight boxes are mentioned, and the route has to be followed    (dependent, some links mentioned)
    bare    the route has to be followed, and only its start is mentioned           (dependent, not mentioned)
    all     the route has to be followed, and all N boxes are mentioned             (dependent, all mentioned)

The mentioned eight are the start, three or four of the route's other seven boxes, and boxes off the route. Which links are
mentioned is random. So inside one prompt the mentioned links can be compared with the links that are not, and a guess
such as "the answer is one of the mentioned boxes" helps both alike.

list and chain are the same text up to their last sentence."""

from __future__ import annotations

import random
from itertools import pairwise
from typing import Any

NAMES = "ABCDEFGHJKLMNPRSTUVWXY"  # no I, O, Q or Z, which look like 1, 0, O and 2
K = 8
QUESTIONS = ("list", "chain", "bare", "all")

INTRO = "The picture shows boxes. Each box has a letter as its name and an arrow to the letter of another box."
MENTION = " {} of the boxes, in no special order: {}."
TASK = {
    "list": " For each of these boxes, in this order, write the letter that it points to.",
    "route": " Start at box {}. Go to the box it points to, then to the box that one points to, and so on, for 8 arrows.",
}
FORMAT = " Write one line per arrow and nothing else, like this: Box ? -> ?"  # no letter here: it would mention a box


def picture(seed: int, n: int = 20) -> dict[str, Any]:
    """The boxes of one picture: names in drawing order, where each points, the route and the boxes to mention."""
    if not 2 * K <= n <= len(NAMES):
        raise ValueError(f"a picture needs {2 * K} to {len(NAMES)} boxes, got {n}")
    rng = random.Random(f"lookups-{seed}")
    names = rng.sample(NAMES, n)
    route = rng.sample(names, K + 1)
    points = {a: rng.choice([b for b in names if b != a]) for a in names}
    points.update(pairwise(route))
    rng.shuffle(names)
    later = rng.sample(route[1:K], 3 + seed % 2)  # 3 or 4 of the seven later boxes of the route
    off = rng.sample([a for a in names if a not in route], K - 1 - len(later))
    some = [route[0], *later, *off]
    rng.shuffle(some)
    everything = rng.sample(names, n)
    return {"seed": seed, "names": names, "points": points, "route": route, "some": some, "everything": everything}


def ask(pic: dict[str, Any], question: str) -> dict[str, Any]:
    """The prompt text, the part of it that list and chain share, and the eight look-ups as (box, value, mentioned)."""
    if question not in QUESTIONS:
        raise ValueError(f"unknown question {question!r}; use one of {QUESTIONS}")
    said = {"bare": [], "all": pic["everything"]}.get(question, pic["some"])
    shared = INTRO + (MENTION.format("All" if question == "all" else "Some", ", ".join(said)) if said else "")
    boxes = pic["some"] if question == "list" else pic["route"][:K]
    task = TASK["list"] if question == "list" else TASK["route"].format(boxes[0])
    links = [(b, pic["points"][b], b in said) for b in boxes]
    return {"text": shared + task + FORMAT, "shared": shared, "links": links}


def draw(pic: dict[str, Any], columns: int = 5, cell: tuple[int, int] = (192, 128)):
    """The picture as a PIL image: one box per cell, its name, an arrow and the letter it points to."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = cell
    rows = -(-len(pic["names"]) // columns)
    img = Image.new("RGB", (columns * w, rows * h), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=h * 0.45)
    for i, a in enumerate(pic["names"]):
        x, y = (i % columns) * w, (i // columns) * h
        d.rectangle([x + 8, y + 8, x + w - 9, y + h - 9], outline="black", width=3)
        mid = y + h // 2
        d.text((x + w * 0.24, mid), a, fill="black", font=font, anchor="mm")
        d.line([x + w * 0.41, mid, x + w * 0.57, mid], fill="black", width=5)
        d.polygon([(x + w * 0.63, mid), (x + w * 0.55, mid - 9), (x + w * 0.55, mid + 9)], fill="black")
        d.text((x + w * 0.77, mid), pic["points"][a], fill="black", font=font, anchor="mm")
    return img
