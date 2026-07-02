"""Configuration for the LLM Council."""

import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter API key. When this is absent, the backend automatically uses
# the local Ollama provider below.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# OpenRouter council members - list of OpenRouter model identifiers.
OPENROUTER_COUNCIL_MODELS = [
    "openai/gpt-5.1",
    "google/gemini-3-pro-preview",
    "anthropic/claude-sonnet-4.6",
    "x-ai/grok-4",
]

# Local Ollama endpoint and known installed models. Keep this list explicit so
# local fallback never tries to pull or route to unknown models.
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://127.0.0.1:11434")
OLLAMA_MODELS = [
    "qwen2.5-coder:7b",
    "llama3.1:latest",
    "llama3.2:latest",
    "phi3:latest",
]
OLLAMA_PREFERRED_MODEL = "qwen2.5-coder:7b"
OLLAMA_DEFAULT_MODEL = os.getenv("OLLAMA_DEFAULT_MODEL", OLLAMA_PREFERRED_MODEL)
OLLAMA_CHAIRMAN_MODEL = OLLAMA_DEFAULT_MODEL

# Public council settings used by the existing orchestration code. OpenRouter
# behavior is preserved when a key exists; otherwise local Ollama is the
# operational default.
COUNCIL_MODELS = OPENROUTER_COUNCIL_MODELS if OPENROUTER_API_KEY else [OLLAMA_DEFAULT_MODEL]
CHAIRMAN_MODEL = "anthropic/claude-opus-4.7" if OPENROUTER_API_KEY else OLLAMA_CHAIRMAN_MODEL

# OpenRouter API endpoint
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Provider request timeouts
OPENROUTER_TIMEOUT = float(os.getenv("OPENROUTER_TIMEOUT", "120"))
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "300"))
OLLAMA_HEALTH_TIMEOUT = float(os.getenv("OLLAMA_HEALTH_TIMEOUT", "2"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "512"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))

# Data directory for conversation storage
DATA_DIR = "data/conversations"
