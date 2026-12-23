"""Turn a model's own answer markup into the form the scorers read.

GLM-4.1V wraps its answer in <answer>...</answer> and marks the key value or box with <|begin_of_box|> and
<|end_of_box|>. The scorers read \\boxed{...} and plain text. Only rows whose answer_format is "glm" are
changed, so text from other models is scored exactly as before."""
from __future__ import annotations

import re
from typing import Optional

_BOX = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.S)
_NUM = r"(-?\d+(?:\.\d+)?)"
# Four numbers inside any brackets, which GLM varies: [..], [[..]], (..), <..>
_FOUR = re.compile(r"^[\[(<{\s]*" + r"\s*,\s*".join([_NUM] * 4) + r"[\])>}\s]*$")


def _boxed(m: "re.Match") -> str:
    body = m.group(1).strip()
    four = _FOUR.match(body)
    return "\\boxed{" + ("[" + ", ".join(four.groups()) + "]" if four else body) + "}"


def plain_text(text: str, answer_format: Optional[str] = None) -> str:
    """`text` ready for scoring. It is returned unchanged unless answer_format is "glm"."""
    if answer_format != "glm":
        return text
    return _BOX.sub(_boxed, text).replace("<answer>", "").replace("</answer>", "")
