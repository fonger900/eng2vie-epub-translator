"""OpenRouter translation engine.

Set OPENROUTER_API_KEY in your .env file.
Optionally set OPENROUTER_MODEL, OPENROUTER_MAX_TOKENS, OPENROUTER_API_BASE,
OPENROUTER_REASONING, OPENROUTER_SITE_URL, and OPENROUTER_SITE_NAME.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import requests

from .base import (
    ENGINES,
    EngineConfig,
    extract_translations,
    http_session,  # noqa: F401 - re-exported for test patching
    openai_compat_translate,
)

if TYPE_CHECKING:
    from ..config import Glossary

DEFAULT_OPENROUTER_CREATIVITY = 0.4
_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_MODEL = "google/gemini-3.5-flash-lite"
_DEFAULT_MAX_TOKENS = 8192
_DEFAULT_REASONING = "minimal"
_VALID_REASONING = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}


def _reasoning_config() -> dict[str, str] | None:
    """Build OpenRouter's unified reasoning config from the environment."""
    value = os.environ.get("OPENROUTER_REASONING", _DEFAULT_REASONING).strip().lower()
    if value in ("", "default"):
        return None
    if value == "off":
        value = "none"
    if value not in _VALID_REASONING:
        allowed = ", ".join(sorted(_VALID_REASONING | {"default"}))
        raise ValueError(f"OPENROUTER_REASONING must be one of: {allowed}")
    return {"effort": value}


def _headers() -> dict[str, str]:
    """Build optional OpenRouter attribution headers."""
    headers: dict[str, str] = {}
    if site_url := os.environ.get("OPENROUTER_SITE_URL"):
        headers["HTTP-Referer"] = site_url
    if site_name := os.environ.get("OPENROUTER_SITE_NAME"):
        headers["X-OpenRouter-Title"] = site_name
    return headers


def openrouter_translate(
    texts: list[str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
) -> list[str]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not found in environment")

    base_url = (os.environ.get("OPENROUTER_API_BASE") or _DEFAULT_BASE_URL).rstrip("/")
    extra_payload: dict[str, Any] = {}
    if reasoning := _reasoning_config():
        extra_payload["reasoning"] = reasoning

    def parse(resp: requests.Response) -> list[str]:
        choice = resp.json()["choices"][0]
        raw = choice["message"].get("content")
        if not raw:
            raise ValueError(
                f"OpenRouter returned empty content "
                f"(finish_reason={choice.get('finish_reason')})"
            )
        return extract_translations(raw)

    return openai_compat_translate(
        "OpenRouter",
        "openrouter",
        f"{base_url}/chat/completions",
        key,
        os.environ.get("OPENROUTER_MODEL") or _DEFAULT_MODEL,
        texts,
        creativity=creativity,
        default_creativity=DEFAULT_OPENROUTER_CREATIVITY,
        max_tokens=int(os.environ.get("OPENROUTER_MAX_TOKENS", _DEFAULT_MAX_TOKENS)),
        glossary=glossary,
        extra_prompt=extra_prompt,
        extra_headers=_headers() or None,
        extra_payload=extra_payload or None,
        parse_fn=parse,
    )


ENGINES["openrouter"] = EngineConfig(
    name="openrouter",
    translate=openrouter_translate,
    char_limit=10_000,
    elem_limit=25,
)
