"""Google Gemini translation engine.

Set GEMINI_API_KEY in your .env file.
Optionally set GEMINI_MODEL to override the model name.
Optionally set GEMINI_MAX_TOKENS to override max output tokens.
Optionally set GEMINI_TIMEOUT to override request timeout in seconds (default: 300).

Thinking is minimized by default to save output tokens and reduce latency.
Gemini 2.5 Flash/Flash-Lite can disable it completely; newer models expose
only a "minimal" (near-off) level.

Token usage tracking and cost estimation are built in — see _GEMINI_PRICING
for per-model rates (update when Google changes pricing).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import requests

from .base import (
    ENGINES,
    EngineConfig,
    RateLimiter,
    build_prompt,
    call_with_retry,
    extract_translations,
    http_session,
    is_cancelled,
)

if TYPE_CHECKING:
    from ..config import Glossary

_DEFAULT_MODEL = "gemini-3.5-flash-lite"
# _DEFAULT_MODEL = "gemini-3.1-pro-preview"

# ── Pricing (USD per 1M tokens) ────────────────────────────────────────────────
_GEMINI_PRICING: dict[str, tuple[float, float]] = {
    # Flash-Lite
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    # Flash
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-3.1-flash": (0.15, 0.60),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.8-flash": (0.75, 3.75),
    # Pro / Gemini 4
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-argon": (2.00, 10.00),
}

# ── Thread-safe token counters ─────────────────────────────────────────────────

_token_lock = threading.Lock()
_prompt_tokens: int = 0
_output_tokens: int = 0
_api_calls: int = 0
_input_chars: int = 0


def _accumulate_usage(body: dict[str, Any]) -> None:
    """Extract and accumulate token usage from a Gemini API response body."""
    usage = body.get("usageMetadata", {})
    if not usage:
        return
    global _prompt_tokens, _output_tokens
    with _token_lock:
        _prompt_tokens += usage.get("promptTokenCount", 0)
        # Thinking tokens are billed at the output rate, so include them.
        _output_tokens += usage.get("candidatesTokenCount", 0) + usage.get(
            "thoughtsTokenCount", 0
        )


def _track_api_call(chars: int) -> None:
    """Track one API call with character count of the input."""
    global _api_calls, _input_chars
    with _token_lock:
        _api_calls += 1
        _input_chars += chars


def get_gemini_usage() -> tuple[int, int]:
    """Return accumulated (prompt_tokens, output_tokens)."""
    with _token_lock:
        return (_prompt_tokens, _output_tokens)


def get_gemini_stats() -> dict[str, int | float]:
    """Return detailed usage stats for post-run analysis."""
    with _token_lock:
        total = _prompt_tokens + _output_tokens
        return {
            "prompt_tokens": _prompt_tokens,
            "output_tokens": _output_tokens,
            "total_tokens": total,
            "api_calls": _api_calls,
            "input_chars": _input_chars,
            "tokens_per_char": total / _input_chars if _input_chars > 0 else 0.0,
            "avg_tokens_per_call": total / _api_calls if _api_calls > 0 else 0.0,
        }


def reset_gemini_usage() -> None:
    """Reset token counters (call at start of each translation run)."""
    global _prompt_tokens, _output_tokens, _api_calls, _input_chars
    with _token_lock:
        _prompt_tokens = 0
        _output_tokens = 0
        _api_calls = 0
        _input_chars = 0


def _resolve_pricing(model: str) -> tuple[float, float]:
    """Resolve (input_price, output_price) for a model string."""
    model = model.removeprefix("models/")
    if model in _GEMINI_PRICING:
        return _GEMINI_PRICING[model]
    for prefix in sorted(_GEMINI_PRICING, key=len, reverse=True):
        if model.startswith(prefix):
            return _GEMINI_PRICING[prefix]
    return (1.25, 10.00)


def estimate_gemini_cost(
    chars: int | list[int],
    model: str | None = None,
    prompt_chars: int = 0,
    elem_counts: int | list[int] | None = None,
    batch: bool = False,
) -> float:
    """Estimate USD cost for translating English text to Vietnamese.

    Rough estimate. Actual cost varies with glossary size, extra prompt,
    creativity, retries/splits on parse failures, and real batch packing.
    Use --verbose to see real token usage after run.

    *elem_counts*, if given, should align with *chars* (one entry per chapter)
    and holds the number of translatable elements (nodes + attrs) in that
    chapter. Batching is limited by whichever of char_limit / elem_limit
    binds first, so omitting this can undercount batches (and thus the
    per-batch system-prompt overhead) for chapters with many short elements.
    """
    model = (model or _get_model()).removeprefix("models/")
    input_price, output_price = _resolve_pricing(model)

    chapters = [chars] if isinstance(chars, int) else chars
    if elem_counts is None:
        elem_counts_list: list[int] = [0] * len(chapters)
    elif isinstance(elem_counts, int):
        elem_counts_list = [elem_counts]
    else:
        elem_counts_list = elem_counts

    elem_limit = ENGINES["gemini"].elem_limit if "gemini" in ENGINES else 50
    batch_size = 10_000
    total_input_tokens = 0.0
    total_output_tokens = 0.0

    for c_chars, n_elems in zip(chapters, elem_counts_list):
        if c_chars == 0:
            continue
        batches_by_chars = max(1, (c_chars + batch_size - 1) // batch_size)
        batches_by_elems = (
            max(1, (n_elems + elem_limit - 1) // elem_limit) if n_elems else 1
        )
        num_batches = max(batches_by_chars, batches_by_elems)

        # Full prompt per batch = system prompt/glossary + JSON-wrapped text
        # slice for that batch. JSON + instructions tokenize poorly
        # (~2 chars/token). This already covers all content chars sent in
        # that batch, so there is no separate "content tokens" term — adding
        # one on top would double-count the same characters.
        batch_chars = c_chars / num_batches
        prompt_tokens_per_batch = (prompt_chars + batch_chars) / 2.0

        total_input_tokens += prompt_tokens_per_batch * num_batches

        # Vietnamese output: ~1.9 chars/token (diacritics expensive) — rough;
        # actual ratio is often worse. Check --verbose "tokens per char" after
        # a run to calibrate.
        total_output_tokens += c_chars / 1.9

    cost = (total_input_tokens / 1_000_000) * input_price + (
        total_output_tokens / 1_000_000
    ) * output_price

    return cost * 0.5 if batch else cost


def actual_gemini_cost(model: str | None = None, batch: bool = False) -> float:
    """Calculate actual USD cost from accumulated token usage."""
    model = (model or _get_model()).removeprefix("models/")
    input_price, output_price = _resolve_pricing(model)
    prompt, output = get_gemini_usage()
    cost = (prompt / 1_000_000) * input_price + (output / 1_000_000) * output_price
    return cost * 0.5 if batch else cost


# ── Safety settings ────────────────────────────────────────────────────────────

_SAFETY_SETTINGS = [
    {"category": c, "threshold": "BLOCK_NONE"}
    for c in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
        "HARM_CATEGORY_CIVIC_INTEGRITY",
    )
]


# ── Thinking config ────────────────────────────────────────────────────────────


# Translation does not need deep reasoning, so keep thinking as low as the
# selected model allows. This cuts output-token cost and latency.
#
# Gemini 2.5 Flash/Flash-Lite accept thinkingBudget=0 (fully off).
# Gemini 2.5 Pro cannot disable thinking (minimum budget is 128).
# Gemini 3+ uses thinkingLevel instead. "minimal" is the lowest level, but is
# unsupported on Pro, Gemini 4, and Gemini 3.8 Flash, so those use "low".
def _thinking_config(model: str) -> dict[str, Any] | None:
    if model.startswith("gemini-2.5"):
        if "pro" in model:
            return {"thinkingBudget": 128}
        return {"thinkingBudget": 0}

    if model.startswith(("gemini-3", "gemini-4")):
        supports_minimal = not (
            "pro" in model or model.startswith(("gemini-4", "gemini-3.8"))
        )
        return {"thinkingLevel": "minimal" if supports_minimal else "low"}

    # Older Gemini models do not support thinkingConfig at all.
    return None


# ── Request/response helpers ──────────────────────────────────────────────────

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_MAX_INLINE_BATCH_BYTES = 19 * 1024 * 1024  # Gemini inline batch limit is 20 MB
_BATCH_TERMINAL_FAILURE_STATES = {
    "JOB_STATE_FAILED",
    "FAILED",
    "JOB_STATE_CANCELLED",
    "CANCELLED",
    "JOB_STATE_EXPIRED",
    "EXPIRED",
}
_BATCH_SUCCESS_STATES = {"JOB_STATE_SUCCEEDED", "SUCCEEDED"}


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found in environment")
    return key


def _get_model() -> str:
    raw = (os.environ.get("GEMINI_MODEL") or _DEFAULT_MODEL).strip()
    return raw.removeprefix("models/")


def build_gemini_request_body(
    texts: list[str],
    model: str | None = None,
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
) -> dict[str, Any]:
    """Build a Gemini generateContent request body for a batch of texts."""
    model = model or _get_model()
    generation_config: dict[str, Any] = {"responseMimeType": "application/json"}
    if thinking := _thinking_config(model):
        generation_config["thinkingConfig"] = thinking
    if creativity is not None:
        generation_config["temperature"] = creativity
    if max_tokens := os.environ.get("GEMINI_MAX_TOKENS"):
        generation_config["maxOutputTokens"] = int(max_tokens)

    prompt = build_prompt(glossary, extra_prompt) + json.dumps(
        {"texts": texts}, ensure_ascii=False
    )
    return {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": generation_config,
        "safetySettings": _SAFETY_SETTINGS,
    }


def _parse_generate_response(body: dict[str, Any]) -> list[str]:
    """Extract translated strings from a single Gemini generateContent body."""
    if "error" in body:
        raise ValueError(f"Gemini API error: {body['error']}")
    if "candidates" not in body or not body["candidates"]:
        finish_reason = None
        if "promptFeedback" in body:
            finish_reason = body["promptFeedback"].get("blockReason")
        raise ValueError(f"Gemini returned no candidates (blocked? {finish_reason})")
    candidate = body["candidates"][0]
    if "finishReason" in candidate and candidate["finishReason"] != "STOP":
        raise ValueError(
            f"Gemini finish reason: {candidate['finishReason']} "
            "(may indicate truncation — try increasing GEMINI_MAX_TOKENS)"
        )
    _accumulate_usage(body)
    raw = candidate["content"]["parts"][0]["text"]
    return extract_translations(raw)


# ── Main translate function ────────────────────────────────────────────────────


def gemini_translate(
    texts: list[str],
    creativity: float | None = None,
    glossary: Glossary | None = None,
    extra_prompt: str = "",
) -> list[str]:
    key = _get_api_key()
    model = _get_model()
    body = build_gemini_request_body(
        texts,
        model=model,
        creativity=creativity,
        glossary=glossary,
        extra_prompt=extra_prompt,
    )
    prompt_len = len(body["contents"][0]["parts"][0]["text"])

    def do_request():
        _track_api_call(prompt_len)
        return http_session.post(
            f"{_GEMINI_API_BASE}/models/{model}:generateContent?key={key}",
            json=body,
            timeout=int(os.environ.get("GEMINI_TIMEOUT", "120")),
        )

    def parse(resp: requests.Response) -> list[str]:
        return _parse_generate_response(resp.json())

    return call_with_retry(
        "Gemini", do_request, parse, limiter=ENGINES["gemini"].limiter
    )


# ── Batch API (async 50% discount) ─────────────────────────────────────────────


def submit_gemini_batch(
    requests_list: list[tuple[str, dict[str, Any]]],
    display_name: str = "eng2vie-epub-translator",
    model: str | None = None,
) -> str:
    """Submit an inline Gemini Batch API job and return its resource name."""
    key = _get_api_key()
    model = (model or _get_model()).removeprefix("models/")

    payload = {
        "batch": {
            "displayName": display_name,
            "inputConfig": {
                "requests": {
                    "requests": [
                        {"request": req, "metadata": {"key": req_key}}
                        for req_key, req in requests_list
                    ]
                }
            },
        }
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(encoded) > _MAX_INLINE_BATCH_BYTES:
        mb = len(encoded) / (1024 * 1024)
        raise RuntimeError(
            f"Batch payload is {mb:.1f} MB, exceeding Gemini's 20 MB inline limit. "
            "Translate fewer chapters at once with --items."
        )

    for req_key, req in requests_list:
        _track_api_call(len(req["contents"][0]["parts"][0]["text"]))

    resp = http_session.post(
        f"{_GEMINI_API_BASE}/models/{model}:batchGenerateContent",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        data=encoded,
        timeout=int(os.environ.get("GEMINI_TIMEOUT", "120")),
    )
    if not resp.ok:
        raise requests.exceptions.HTTPError(
            f"Gemini batch {resp.status_code}: {resp.text[:1000]}",
            response=resp,
        )
    data = resp.json()
    name = data.get("name")
    if not name:
        raise RuntimeError(f"Gemini batch response missing job name: {data}")
    return str(name)


def get_gemini_batch(batch_name: str) -> dict[str, Any]:
    """Fetch current status and output of a Gemini Batch API job."""
    key = _get_api_key()
    resp = http_session.get(
        f"{_GEMINI_API_BASE}/{batch_name.lstrip('/')}",
        headers={"x-goog-api-key": key},
        timeout=int(os.environ.get("GEMINI_TIMEOUT", "120")),
    )
    resp.raise_for_status()
    return resp.json()


def _extract_batch_state(job_data: dict[str, Any]) -> str:
    metadata = job_data.get("metadata")
    if isinstance(metadata, dict) and metadata.get("state"):
        return str(metadata["state"])
    return str(job_data.get("state", ""))


def _extract_inlined_responses(job_data: dict[str, Any]) -> list[dict[str, Any]]:
    for container_key in ("response", "output"):
        container = job_data.get(container_key)
        if not isinstance(container, dict):
            continue
        inlined = container.get("inlinedResponses")
        if isinstance(inlined, dict):
            for list_key in ("inlinedResponses", "responses"):
                items = inlined.get(list_key)
                if isinstance(items, list):
                    return items
    return []


def wait_for_gemini_batch(
    batch_name: str,
    poll_interval: int = 30,
    on_status: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Poll a Gemini Batch job until it succeeds or fails."""
    t0 = time.monotonic()
    while True:
        if is_cancelled():
            raise KeyboardInterrupt("Translation cancelled by user")

        try:
            job_data = get_gemini_batch(batch_name)
        except requests.exceptions.RequestException:
            # Transient polling error; wait and try again next interval.
            job_data = {}

        if job_data:
            state = _extract_batch_state(job_data)
            if on_status:
                on_status(state or "PENDING", time.monotonic() - t0)

            if state in _BATCH_TERMINAL_FAILURE_STATES:
                err = job_data.get("error") or job_data.get("metadata", {})
                raise RuntimeError(
                    f"Gemini batch {batch_name} ended with {state}: {err}"
                )

            if state in _BATCH_SUCCESS_STATES or (
                job_data.get("done") is True
                and state not in _BATCH_TERMINAL_FAILURE_STATES
            ):
                if job_data.get("error"):
                    raise RuntimeError(
                        f"Gemini batch {batch_name} failed: {job_data['error']}"
                    )
                return job_data

        from .base import _cancel_event

        if _cancel_event:
            if _cancel_event.wait(timeout=poll_interval):
                raise KeyboardInterrupt("Translation cancelled by user")
        else:
            time.sleep(poll_interval)


def parse_gemini_batch_responses(
    job_data: dict[str, Any],
    expected_keys: list[str],
) -> dict[str, list[str] | None]:
    """Parse completed Gemini batch responses into a key -> translations map.

    Any item that errored or failed JSON/candidate parsing maps to None so
    the caller can fall back to synchronous translation for that batch only.
    """
    items = _extract_inlined_responses(job_data)
    results: dict[str, list[str] | None] = {k: None for k in expected_keys}

    for idx, item in enumerate(items):
        meta = item.get("metadata")
        key = meta.get("key") if isinstance(meta, dict) else None
        if not key and idx < len(expected_keys):
            key = expected_keys[idx]
        if not key or key not in results:
            continue

        if item.get("error"):
            continue
        resp_body = item.get("response")
        if not isinstance(resp_body, dict):
            continue
        try:
            results[key] = _parse_generate_response(resp_body)
        except Exception:  # noqa: BLE001 - let caller retry this batch synchronously
            results[key] = None

    return results


ENGINES["gemini"] = EngineConfig(
    name="gemini",
    translate=gemini_translate,
    char_limit=10_000,
    elem_limit=50,
    limiter=RateLimiter(rpm=15),
)
