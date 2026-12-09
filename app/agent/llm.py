"""The LLM client. Ollama, OpenAI and Anthropic all serve the same OpenAI-style
`/chat/completions` API, so one small HTTP client covers the three; LLM_PROVIDER and
LLM_MODEL in .env pick which one."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import httpx

from app.config import Settings, get_settings

BASE_URLS = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com/v1"}


class LLM:
    def __init__(self, settings: Settings | None = None) -> None:
        s = settings or get_settings()
        key = {"openai": s.openai_api_key, "anthropic": s.anthropic_api_key}.get(s.llm_provider)
        if s.llm_provider != "ollama" and key is None:
            raise RuntimeError(f"LLM_PROVIDER={s.llm_provider} needs its API key in .env")
        self.model = s.llm_model
        self.url = BASE_URLS.get(s.llm_provider, s.ollama_base_url.rstrip("/") + "/v1")
        self.headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """One chat completion; returns the response JSON (choices, usage)."""
        response = httpx.post(
            f"{self.url}/chat/completions",
            json={"model": self.model, "messages": messages, "tools": tools, "temperature": 0},
            headers=self.headers,
            timeout=120,
        )
        response.raise_for_status()
        return response.json()


def cost_usd(input_tokens: int, output_tokens: int, settings: Settings) -> Decimal:
    per_token = Decimal(1_000_000)
    return (input_tokens * settings.llm_price_in + output_tokens * settings.llm_price_out) / (
        per_token
    )
