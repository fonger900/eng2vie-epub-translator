"""Alibaba Cloud Model Studio (DashScope) translation engine.

Set DASHSCOPE_API_KEY in your .env file.
Optionally set DASHSCOPE_API_BASE to override the API endpoint.
Optionally set DASHSCOPE_WORKSPACE_ID for custom workspace deployments.
Optionally set DASHSCOPE_MODEL to override the model name.
Optionally set DASHSCOPE_MAX_TOKENS to override the max token count (default: 8192).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from .base import ENGINES, EngineConfig, openai_compat_translate

if TYPE_CHECKING:
    from ..config import Glossary

DEFAULT_ALIBABA_CREATIVITY = 0.4
_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_MODEL = "qwen-mt-plus"
_DEFAULT_MAX_TOKENS = 8192


def alibaba_translate(
    texts: list[str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
) -> list[str]:
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY not found in environment")

    base_url = os.environ.get("DASHSCOPE_API_BASE")
    if not base_url:
        workspace_id = os.environ.get("DASHSCOPE_WORKSPACE_ID")
        if workspace_id:
            base_url = f"https://ws-{workspace_id}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
        else:
            base_url = _DEFAULT_BASE_URL

    return openai_compat_translate(
        "Alibaba",
        "alibaba",
        f"{base_url.rstrip('/')}/chat/completions",
        key,
        os.environ.get("DASHSCOPE_MODEL") or _DEFAULT_MODEL,
        texts,
        creativity=creativity,
        default_creativity=DEFAULT_ALIBABA_CREATIVITY,
        max_tokens=int(os.environ.get("DASHSCOPE_MAX_TOKENS", _DEFAULT_MAX_TOKENS)),
        glossary=glossary,
        extra_prompt=extra_prompt,
    )


ENGINES["alibaba"] = EngineConfig(
    name="alibaba",
    translate=alibaba_translate,
    char_limit=8_000,
    elem_limit=20,
)
