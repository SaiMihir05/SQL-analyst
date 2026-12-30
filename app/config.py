"""Central configuration, loaded from environment variables / .env."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///data/shop.db")

# Any provider supported by langchain's init_chat_model:
#   google_genai | openai | anthropic | ollama | groq | ...
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "google_genai")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")

MAX_ATTEMPTS: int = int(os.getenv("MAX_ATTEMPTS", "3"))
MAX_ROWS: int = int(os.getenv("MAX_ROWS", "500"))

# Schema RAG: prune prompt schema when a DB exceeds this many tables.
SCHEMA_RAG_THRESHOLD: int = int(os.getenv("SCHEMA_RAG_THRESHOLD", "10"))
SCHEMA_TOP_K: int = int(os.getenv("SCHEMA_TOP_K", "8"))


def get_llm():
    """Build the chat model. Swapping providers is a .env change, not a code change."""
    from langchain.chat_models import init_chat_model

    return init_chat_model(LLM_MODEL, model_provider=LLM_PROVIDER, temperature=0)
