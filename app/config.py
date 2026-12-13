"""Application settings, read from environment variables and `.env`."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://wakil:wakil@localhost:5432/wakil"

    # All three serve the same OpenAI-style chat API (app/agent/llm.py).
    llm_provider: Literal["ollama", "openai", "anthropic"] = "ollama"
    llm_model: str = "qwen2.5:7b"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"
    # USD per million tokens, for cost per run. 0 for local models; set them for paid ones.
    llm_price_in: Decimal = Decimal("0")
    llm_price_out: Decimal = Decimal("0")

    embedding_provider: Literal["hash", "sentence-transformers"] = "hash"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Business rules. Enforced in code (app/guardrails/rules.py), never only in a prompt.
    refund_limit_mad: Decimal = Decimal("500")
    refund_window_days: int = 14

    # Dashboard admin login (phase 4)
    admin_username: str = "admin"
    admin_password: SecretStr = SecretStr("change-me")

    policies_dir: Path = ROOT_DIR / "data" / "policies"
    prompts_dir: Path = ROOT_DIR / "prompts"


@lru_cache
def get_settings() -> Settings:
    return Settings()
