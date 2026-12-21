"""Typed configuration from ``AML_``-prefixed environment variables (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AML_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "agent-memory-layer"

    # --- LLM (write-path extraction + the demo assistant). "fake" = deterministic, offline.
    llm_provider: Literal["claude", "fake"] = "fake"
    claude_model: str = "claude-opus-5-5"
    claude_extract_effort: Effort = "low"  # extraction is a narrow structured task
    claude_chat_effort: Effort = "medium"
    claude_max_tokens: int = 16000
    claude_fallbacks: bool = True  # server-side fallback beta
    max_tool_steps: int = 6

    # --- Storage
    store: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql://aml:aml@localhost:5432/aml"
    embedding_provider: Literal["hashing", "fastembed"] = "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 256

    # --- Retrieval (docs/adr/0003-retrieval-scoring.md)
    w_vector: float = 0.45
    w_keyword: float = 0.30
    w_recency: float = 0.10
    w_importance: float = 0.15
    min_relevance: float = 0.12  # (vector+keyword) relevance below this is never returned
    recency_half_life_days: float = 30.0
    history_boost: float = 0.15  # added to superseded versions when the query asks about the past
    candidate_pool: int = 40
    top_k: int = 8
    token_budget: int = 300

    # --- Update logic
    dedupe_threshold: float = 0.88  # cosine at/above which an unslotted memory is a duplicate

    # --- Decay & retention (docs/adr/0004-privacy-and-deletion.md)
    episodic_half_life_days: float = 45.0
    forget_threshold: float = 0.12  # episodic memories decayed below this are archived
    # Category or PII tag -> days. Expired memories are hard-deleted with a tombstone.
    retention_days: dict[str, int] = Field(default_factory=lambda: {"event": 365, "health": 90})
    blocked_pii: str = "credit_card,gov_id"  # never stored

    # --- API auth. "api_key:user_id" pairs, comma-separated. Identity always comes from the key.
    api_keys: str = "dev-key-alice:alice,dev-key-bob:bob"
    admin_key: str = "dev-admin-key"

    def blocked_pii_tags(self) -> set[str]:
        return set(_csv(self.blocked_pii))

    def principals(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for entry in _csv(self.api_keys):
            key, _, user = entry.partition(":")
            if key and user:
                out[key] = user
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
