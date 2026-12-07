"""Settings read from the environment (.env), with safe local defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = DATA / "models"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

AIRBNB_CITY = "amsterdam"
AIRBNB_SNAPSHOT = "2026-09-16"
AIRBNB_BASE = ("https://data.insideairbnb.com/the-netherlands/north-holland/amsterdam/"
               f"{AIRBNB_SNAPSHOT}")


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


ADMIN_DATABASE_URL = env("ADMIN_DATABASE_URL",
                         "postgresql://lab_admin:lab_admin_local_only@127.0.0.1:5433/pmsai?sslmode=disable")
READONLY_DATABASE_URL = env("READONLY_DATABASE_URL",
                            "postgresql://portfolio_reader:reader_local_only@127.0.0.1:5433/pmsai?sslmode=disable")
EMBEDDING_MODEL = env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


@dataclass(frozen=True)
class LlmSettings:
    provider: str
    base_url: str | None
    model: str
    api_key: str


def llm_settings(provider: str | None = None, model: str | None = None) -> LlmSettings:
    provider = (provider or env("LLM_PROVIDER", "lmstudio")).lower()
    if provider == "lmstudio":
        return LlmSettings(provider, env("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
                           model or env("LMSTUDIO_MODEL", "qwen/qwen3.5-9b"), "lm-studio")
    if provider == "ollama":
        return LlmSettings(provider, env("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                           model or env("OLLAMA_MODEL", "qwen2.5-coder:7b"), "ollama")
    if provider == "openai":
        key = env("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("LLM_PROVIDER=openai needs OPENAI_API_KEY in .env")
        return LlmSettings(provider, None, model or env("OPENAI_MODEL", "gpt-4o-mini"), key)
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; use lmstudio, ollama or openai")
