"""DeepSeek translation engine."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .base import ENGINES, EngineConfig, openai_compat_translate

if TYPE_CHECKING:
    from ..config import Glossary

DEFAULT_DEEPSEEK_CREATIVITY = 0.4


def deepseek_translate(
    texts: list[str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
) -> list[str]:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not found in environment")

    return openai_compat_translate(
        "DeepSeek",
        "deepseek",
        "https://api.deepseek.com/chat/completions",
        key,
        "deepseek-v4-flash",
        texts,
        creativity=creativity,
        default_creativity=DEFAULT_DEEPSEEK_CREATIVITY,
        glossary=glossary,
        extra_prompt=extra_prompt,
    )


ENGINES["deepseek"] = EngineConfig(
    name="deepseek",
    translate=deepseek_translate,
    char_limit=10_000,
    elem_limit=25,
)
