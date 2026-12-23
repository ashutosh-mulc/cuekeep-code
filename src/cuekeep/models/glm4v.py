"""The GLM-4.1V adapter. Loading, the image token spans and generation are the same as Qwen3-VL's in
transformers, so only the system prompt differs: GLM's chat template takes it as a plain string."""
from __future__ import annotations

from typing import Any, Dict

from .qwen3_vl import Qwen3VLAdapter


class GLM4vAdapter(Qwen3VLAdapter):
    """GLM-4.1V through transformers."""

    def system_message(self, system: str) -> Dict[str, Any]:
        return {"role": "system", "content": system}
