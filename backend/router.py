"""Model routing per MODEL_ROUTING.md policy.

Lookup table from task-kind → model-id, with provider-specific formats.

The policy is intentionally small and explicit. Three tiers:

- default — scan / doc / grep / simple code (Sonnet 4.6)
- hard    — debug, security, refactor, final review (Opus 4.7)
- cheap   — repetitive logging, cleanup, watchdog (Haiku 4.5 / phi3 local)

When OPENROUTER_API_KEY is absent, callers route to local Ollama models.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Optional


Provider = Literal["openrouter", "anthropic", "local"]


class Tier(str, Enum):
    DEFAULT = "default"
    HARD = "hard"
    CHEAP = "cheap"


@dataclass(frozen=True)
class ModelSpec:
    openrouter_id: str
    anthropic_id: str
    local_id: str
    supports_thinking: bool  # if True, payload should add adaptive reasoning
    description: str


MODELS: dict[Tier, ModelSpec] = {
    Tier.DEFAULT: ModelSpec(
        openrouter_id="anthropic/claude-sonnet-4.6",
        anthropic_id="claude-sonnet-4-6",
        local_id="qwen2.5-coder:7b",
        supports_thinking=False,
        description="Sonnet 4.6 — balanced default for scan/doc/grep/simple code",
    ),
    Tier.HARD: ModelSpec(
        openrouter_id="anthropic/claude-opus-4.7",
        anthropic_id="claude-opus-4-7",
        local_id="qwen2.5-coder:7b",
        supports_thinking=True,
        description="Opus 4.7 — hard debug / security / refactor / final review",
    ),
    Tier.CHEAP: ModelSpec(
        openrouter_id="anthropic/claude-haiku-4.5",
        anthropic_id="claude-haiku-4-5-20251001",
        local_id="phi3:latest",
        supports_thinking=False,
        description="Haiku 4.5 — repetitive logging, cleanup, watchdog (cheap)",
    ),
}


LOCAL_MODELS = {
    "qwen2.5-coder:7b",
    "llama3.1:latest",
    "llama3.2:latest",
    "phi3:latest",
}
LOCAL_DEFAULT_MODEL = "qwen2.5-coder:7b"


# Task-kind keywords → tier. Add more as task taxonomy stabilizes.
TASK_KIND_TO_TIER: dict[str, Tier] = {
    # default tier
    "scan": Tier.DEFAULT,
    "doc": Tier.DEFAULT,
    "docs": Tier.DEFAULT,
    "grep": Tier.DEFAULT,
    "simple_code": Tier.DEFAULT,
    "simple": Tier.DEFAULT,
    "council_member": Tier.DEFAULT,  # standard LLM Council Stage 1/2 query
    # hard tier
    "hard_debug": Tier.HARD,
    "debug": Tier.HARD,
    "security": Tier.HARD,
    "sec_patch": Tier.HARD,
    "refactor": Tier.HARD,
    "final_review": Tier.HARD,
    "synthesis": Tier.HARD,  # chairman / final synthesis benefits from xhigh
    "chairman": Tier.HARD,
    # cheap tier
    "logging": Tier.CHEAP,
    "cleanup": Tier.CHEAP,
    "watchdog": Tier.CHEAP,
    "triage": Tier.CHEAP,
    "cloudbot": Tier.CHEAP,
}


def active_provider(openrouter_api_key: Optional[str] = None) -> Provider:
    """Select the provider from the current environment.

    OpenRouter is used only when a key is present. Otherwise requests route to
    the local Ollama provider.
    """
    key = openrouter_api_key if openrouter_api_key is not None else os.getenv("OPENROUTER_API_KEY")
    return "openrouter" if key else "local"


def normalize_local_model(model_id: str) -> str:
    """Return an allowed local model, falling back to the operational default."""
    default_model = os.getenv("OLLAMA_DEFAULT_MODEL", LOCAL_DEFAULT_MODEL)
    if default_model not in LOCAL_MODELS:
        default_model = LOCAL_DEFAULT_MODEL
    return model_id if model_id in LOCAL_MODELS else default_model


def route(task_kind: str, provider: Optional[Provider] = None) -> str:
    """Return the model identifier for the task_kind + provider.

    Unknown task kinds fall back to default tier.
    """
    provider = provider or active_provider()
    tier = TASK_KIND_TO_TIER.get(task_kind.lower(), Tier.DEFAULT)
    spec = MODELS[tier]
    if provider == "openrouter":
        return spec.openrouter_id
    if provider == "anthropic":
        return spec.anthropic_id
    if provider == "local":
        return spec.local_id
    raise ValueError(f"Unsupported provider: {provider}")


def spec_for(task_kind: str) -> ModelSpec:
    """Return the full ModelSpec so callers can decide on thinking/payload shape."""
    tier = TASK_KIND_TO_TIER.get(task_kind.lower(), Tier.DEFAULT)
    return MODELS[tier]


def is_thinking_model(model_id: str) -> bool:
    """Heuristic for whether a model identifier supports thinking/reasoning.

    Used by openrouter.py to decide payload shape (skip temperature/top_p/top_k,
    add adaptive reasoning block).
    """
    needle = model_id.lower()
    return any(s in needle for s in ("opus-4-7", "opus-4.7", "opus-4_7"))


__all__ = [
    "LOCAL_DEFAULT_MODEL",
    "LOCAL_MODELS",
    "MODELS",
    "ModelSpec",
    "Tier",
    "TASK_KIND_TO_TIER",
    "active_provider",
    "is_thinking_model",
    "normalize_local_model",
    "route",
    "spec_for",
]
