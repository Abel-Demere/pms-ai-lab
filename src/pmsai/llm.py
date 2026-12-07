"""One small client for every provider.

LM Studio, Ollama and OpenAI all speak the OpenAI chat-completions protocol, so
switching provider only changes the base URL, model name and key.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from openai import OpenAI

from .config import LlmSettings, llm_settings


@dataclass
class LlmReply:
    text: str
    seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None


class Llm:
    def __init__(self, settings: LlmSettings | None = None):
        self.settings = settings or llm_settings()
        self.client = OpenAI(base_url=self.settings.base_url, api_key=self.settings.api_key,
                             timeout=180)

    @property
    def name(self) -> str:
        return f"{self.settings.provider}:{self.settings.model}"

    def chat(self, system: str, user: str, max_tokens: int = 600, temperature: float = 0.0,
             json_schema: dict | None = None) -> LlmReply:
        """json_schema asks the server for structured output (constrained decoding), so the
        reply is valid JSON of that shape. LM Studio, Ollama's OpenAI endpoint and OpenAI accept it."""
        extra = {}
        if self.settings.provider == "lmstudio":
            # Qwen3.5 "thinks" by default and spends the whole budget on hidden
            # reasoning; LM Studio turns that off with reasoning_effort="none".
            extra["reasoning_effort"] = "none"
        if json_schema is not None:
            extra["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "reply", "strict": True, "schema": json_schema}}
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.settings.model, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **extra)
        usage = response.usage
        return LlmReply(response.choices[0].message.content or "", time.perf_counter() - started,
                        usage.prompt_tokens if usage else None,
                        usage.completion_tokens if usage else None)


_FENCE = re.compile(r"```(?:[a-zA-Z]+)?\s*(.*?)```", re.S)


def strip_fences(text: str) -> str:
    match = _FENCE.search(text)
    return (match.group(1) if match else text).strip()


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a model reply (tolerates code fences and prose)."""
    body = strip_fences(text)
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in reply: {text[:200]!r}")
    return json.loads(body[start:end + 1])
