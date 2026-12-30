"""OpenRouter translation engine.

Set OPENROUTER_API_KEY in your .env file.
Optionally set OPENROUTER_MODEL, OPENROUTER_MAX_TOKENS, OPENROUTER_API_BASE,
OPENROUTER_REASONING, OPENROUTER_SITE_URL, and OPENROUTER_SITE_NAME.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import requests

from .base import (
    ENGINES,
    EngineConfig,
    build_prompt,
    extract_translations,
    http_session,
    is_cancelled,
    openai_compat_translate,
)

if TYPE_CHECKING:
    from ..config import Glossary

DEFAULT_OPENROUTER_CREATIVITY = 0.4
_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_MODEL = "google/gemini-3.5-flash-lite"
_DEFAULT_MAX_TOKENS = 8192
_MIN_MAX_TOKENS = 1024
_DEFAULT_REASONING = "minimal"
_VALID_REASONING = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
_BATCH_TERMINAL_FAILURE_STATES = {"failed", "expired", "cancelled"}
_BATCH_SUCCESS_STATE = "completed"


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


def _get_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not found in environment")
    return key


def _get_base_url() -> str:
    return (os.environ.get("OPENROUTER_API_BASE") or _DEFAULT_BASE_URL).rstrip("/")


def _get_model() -> str:
    return (os.environ.get("OPENROUTER_MODEL") or _DEFAULT_MODEL).strip()


def _batch_model() -> str:
    """OpenRouter batch jobs use the normal model slug, not the ``:batch`` variant."""
    return _get_model().removesuffix(":batch")


def _auth_headers() -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {_get_api_key()}",
        "Content-Type": "application/json",
    }
    headers.update(_headers())
    return headers


def _request_max_tokens(texts: list[str]) -> int:
    """Size max_tokens to the batch so provider cost estimates stay realistic."""
    cap = int(os.environ.get("OPENROUTER_MAX_TOKENS", _DEFAULT_MAX_TOKENS))
    needed = int(sum(len(t) for t in texts) / 1.3) + 16 * len(texts) + 64
    return min(cap, max(_MIN_MAX_TOKENS, needed))


def build_openrouter_request_body(
    texts: list[str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
    model: str | None = None,
) -> dict[str, Any]:
    """Build a Chat Completions request body for one OpenRouter batch item."""
    body: dict[str, Any] = {
        "model": model or _batch_model(),
        "messages": [
            {
                "role": "user",
                "content": build_prompt(glossary, extra_prompt)
                + json.dumps({"texts": texts}, ensure_ascii=False),
            }
        ],
        "temperature": (
            DEFAULT_OPENROUTER_CREATIVITY if creativity is None else creativity
        ),
        "max_tokens": _request_max_tokens(texts),
        "response_format": {"type": "json_object"},
    }
    if reasoning := _reasoning_config():
        body["reasoning"] = reasoning
    return body


def openrouter_translate(
    texts: list[str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
) -> list[str]:
    key = _get_api_key()
    base_url = _get_base_url()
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
        _get_model(),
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


# ── Batch API (async ~50% discount) ────────────────────────────────────────────


def submit_openrouter_batch(
    requests_list: list[tuple[str, dict[str, Any]]],
    model: str | None = None,
) -> str:
    """Submit an OpenRouter batch job and return its id."""
    payload = {
        "endpoint": "/v1/chat/completions",
        "model": (model or _batch_model()).removesuffix(":batch"),
        "requests": [
            {"custom_id": req_key, "body": body} for req_key, body in requests_list
        ],
    }
    resp = http_session.post(
        f"{_get_base_url()}/batches",
        headers=_auth_headers(),
        json=payload,
        timeout=int(os.environ.get("OPENROUTER_TIMEOUT", "120")),
    )
    if not resp.ok:
        raise RuntimeError(
            f"OpenRouter batch submit failed ({resp.status_code}): {resp.text[:1000]}"
        )
    data = resp.json()
    batch_id = data.get("id")
    if not batch_id:
        raise RuntimeError(f"OpenRouter batch response missing id: {data}")
    return str(batch_id)


def get_openrouter_batch(batch_id: str) -> dict[str, Any]:
    """Fetch the current status and results of an OpenRouter batch job."""
    resp = http_session.get(
        f"{_get_base_url()}/batches/{batch_id}",
        headers=_auth_headers(),
        timeout=int(os.environ.get("OPENROUTER_TIMEOUT", "120")),
    )
    resp.raise_for_status()
    return resp.json()


def wait_for_openrouter_batch(
    batch_id: str,
    poll_interval: int = 30,
    on_status: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Poll an OpenRouter batch until it completes or fails."""
    t0 = time.monotonic()
    while True:
        if is_cancelled():
            raise KeyboardInterrupt("Translation cancelled by user")

        try:
            job_data = get_openrouter_batch(batch_id)
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 0
            if status and status != 429 and status < 500:
                raise RuntimeError(
                    f"OpenRouter batch {batch_id} poll failed ({status}): {exc}"
                ) from exc
            job_data = {}
        except requests.exceptions.RequestException:
            job_data = {}

        if job_data:
            state = str(job_data.get("status", ""))
            if on_status:
                on_status(state or "pending", time.monotonic() - t0)

            if state in _BATCH_TERMINAL_FAILURE_STATES:
                error = job_data.get("error")
                if isinstance(error, dict):
                    error = error.get("message") or error
                raise RuntimeError(
                    f"OpenRouter batch {batch_id} ended with {state}: {error}"
                )
            if state == _BATCH_SUCCESS_STATE and job_data.get("results") is not None:
                return job_data

        from .base import _cancel_event

        if _cancel_event:
            if _cancel_event.wait(timeout=poll_interval):
                raise KeyboardInterrupt("Translation cancelled by user")
        else:
            time.sleep(poll_interval)


def parse_openrouter_batch_results(
    job_data: dict[str, Any],
    expected_keys: list[str],
) -> dict[str, list[str] | None]:
    """Parse OpenRouter batch results into a key -> translations map.

    Failed or malformed items map to None so the caller can fall back to a
    synchronous request for just that item.
    """
    results: dict[str, list[str] | None] = {key: None for key in expected_keys}
    items = job_data.get("results")
    if not isinstance(items, list):
        return results

    for item in items:
        if not isinstance(item, dict) or item.get("error"):
            continue
        key = item.get("custom_id")
        if not isinstance(key, str) or key not in results:
            continue
        response = item.get("response")
        body = response.get("body") if isinstance(response, dict) else None
        if not isinstance(body, dict):
            continue
        try:
            choice = body["choices"][0]
            raw = choice["message"].get("content")
            if not raw:
                continue
            results[key] = extract_translations(raw)
        except Exception:  # noqa: BLE001 - retry this item synchronously
            results[key] = None

    return results


ENGINES["openrouter"] = EngineConfig(
    name="openrouter",
    translate=openrouter_translate,
    char_limit=10_000,
    elem_limit=25,
)
