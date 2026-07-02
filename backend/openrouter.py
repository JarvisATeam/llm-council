"""Provider client for making LLM requests.

Payload shaping rules (per MODEL_ROUTING.md / 2026-05-26 policy):

- Opus 4.7 (thinking-capable model): never send temperature/top_p/top_k.
  Pass adaptive reasoning via `reasoning: {effort: ...}` instead of a fixed
  budget_tokens, so the model decides the budget itself.
- Sonnet 4.6 / Haiku 4.5: also don't send sampling params unless explicitly
  requested by the caller (keeps payload uniform across tiers).
"""

import httpx
import os
from typing import Any, Dict, List, Optional

from .config import (
    OLLAMA_API_URL,
    OLLAMA_HEALTH_TIMEOUT,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TIMEOUT,
    OPENROUTER_API_KEY,
    OPENROUTER_API_URL,
    OPENROUTER_TIMEOUT,
)
from .router import active_provider, is_thinking_model, normalize_local_model


class ProviderUnavailable(RuntimeError):
    """Raised when no configured provider can service a request."""


def _sanitize_error(exc: Exception) -> str:
    """Return a useful provider error without leaking credentials."""
    text = str(exc) or exc.__class__.__name__
    key = os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY
    if key:
        text = text.replace(key, "[redacted]")
    return text.replace("Bearer ", "Bearer [redacted] ")


def build_payload(
    model: str,
    messages: List[Dict[str, str]],
    *,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct an OpenRouter chat completion payload.

    Rules:
    - Never includes temperature, top_p, or top_k. Thinking models reject them
      and non-thinking ones don't need tuning for the council use case.
    - If the model is a thinking model, attach adaptive reasoning (effort
      keyword, not budget_tokens). `reasoning_effort` overrides the default.
    """
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }

    if is_thinking_model(model):
        # Adaptive reasoning — model decides budget internally.
        # OpenRouter accepts reasoning.effort: "low" | "medium" | "high"
        # (and Opus 4.7 supports "xhigh" — try high first for compatibility).
        effort = reasoning_effort or "high"
        payload["reasoning"] = {"effort": effort}

    return payload


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Query a single model via the selected provider.

    Args:
        model: OpenRouter model identifier (e.g., "anthropic/claude-opus-4.7")
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout in seconds
        reasoning_effort: Optional override for thinking models ("low"/"medium"/"high"/"xhigh")

    Returns:
        Response dict with 'content' and optional 'reasoning_details', or None if failed
    """
    provider = active_provider()
    if provider == "local":
        return await query_ollama_model(model, messages, timeout=timeout)
    return await query_openrouter_model(
        model,
        messages,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
    )


async def query_openrouter_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Query a single model via OpenRouter API."""
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY
    if not openrouter_api_key:
        print("Provider error: OPENROUTER_API_KEY is not set; OpenRouter is disabled.")
        return None

    headers = {
        "Authorization": f"Bearer {openrouter_api_key}",
        "Content-Type": "application/json",
    }

    payload = build_payload(model, messages, reasoning_effort=reasoning_effort)

    try:
        async with httpx.AsyncClient(timeout=timeout or OPENROUTER_TIMEOUT) as client:
            response = await client.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()

            data = response.json()
            message = data['choices'][0]['message']

            return {
                'content': message.get('content'),
                'reasoning_details': message.get('reasoning_details'),
                # Surface usage if OpenRouter returns it — useful for cost tracking.
                'usage': data.get('usage'),
                'provider': 'openrouter',
                'model': model,
            }

    except Exception as e:
        print(f"Provider error querying OpenRouter model {model}: {_sanitize_error(e)}")
        return None


async def is_ollama_healthy(timeout: Optional[float] = None) -> bool:
    """Return True when the local Ollama daemon responds on its tags endpoint."""
    try:
        async with httpx.AsyncClient(timeout=timeout or OLLAMA_HEALTH_TIMEOUT) as client:
            response = await client.get(f"{OLLAMA_API_URL}/api/tags")
            response.raise_for_status()
        return True
    except Exception as e:
        print(f"Provider error: Ollama health check failed: {_sanitize_error(e)}")
        return False


async def query_ollama_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Query a single local model via Ollama's chat API."""
    local_model = normalize_local_model(model)

    if not await is_ollama_healthy():
        print("Provider error: local Ollama is unavailable and OPENROUTER_API_KEY is not set.")
        return None

    payload = {
        "model": local_model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": OLLAMA_NUM_PREDICT,
            "temperature": 0.2,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=timeout or OLLAMA_TIMEOUT) as client:
            response = await client.post(f"{OLLAMA_API_URL}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()

            message = data.get("message") or {}
            content = message.get("content") or data.get("response")
            if not content:
                print(f"Provider error: Ollama model {local_model} returned an empty response.")
                return None

            return {
                "content": content,
                "reasoning_details": None,
                "usage": {
                    "prompt_eval_count": data.get("prompt_eval_count"),
                    "eval_count": data.get("eval_count"),
                },
                "provider": "ollama",
                "model": local_model,
            }
    except Exception as e:
        print(f"Provider error querying Ollama model {local_model}: {_sanitize_error(e)}")
        return None


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]],
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel.

    Args:
        models: List of OpenRouter model identifiers
        messages: List of message dicts to send to each model

    Returns:
        Dict mapping model identifier to response dict (or None if failed)
    """
    import asyncio

    tasks = [query_model(model, messages) for model in models]
    responses = await asyncio.gather(*tasks)
    return {model: response for model, response in zip(models, responses)}
