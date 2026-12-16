"""Typed settings loaded from environment variables and `.env`."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4.1-mini"
    openai_timeout_seconds: float = 30.0
    llm_enabled: bool = Field(default=True, alias="FREIGHT_LLM_ENABLED")

    # MCP
    mcp_timeout_seconds: float = Field(default=10.0, alias="FREIGHT_MCP_TIMEOUT_SECONDS")
    bookings_db: str = Field(default="bookings.db", alias="FREIGHT_BOOKINGS_DB")

    # Sanctions thresholds (consumed by the MCP server)
    sanctions_confirmed_score: float = Field(default=0.92, alias="FREIGHT_SANCTIONS_CONFIRMED_SCORE")
    sanctions_potential_score: float = Field(default=0.80, alias="FREIGHT_SANCTIONS_POTENTIAL_SCORE")

    # Financial guardrails
    approval_threshold_usd: Decimal = Field(default=Decimal("100000"), alias="FREIGHT_APPROVAL_THRESHOLD_USD")

    # Persistence
    checkpoint_db: str = Field(default="freight.db", alias="FREIGHT_CHECKPOINT_DB")
    payload_db: str = Field(default="payloads.db", alias="FREIGHT_PAYLOAD_DB")

    # Loop bounds and memory lifecycle
    max_schema_retries: int = Field(default=2, ge=0, alias="FREIGHT_MAX_SCHEMA_RETRIES")
    max_review_rounds: int = Field(default=5, ge=1, alias="FREIGHT_MAX_REVIEW_ROUNDS")
    recursion_limit: int = Field(default=60, ge=10, alias="FREIGHT_RECURSION_LIMIT")
    routes_top_k: int = Field(default=3, ge=1, alias="FREIGHT_ROUTES_TOP_K")
    message_window: int = Field(default=12, ge=2, alias="FREIGHT_MESSAGE_WINDOW")
    max_errors: int = Field(default=50, ge=1, alias="FREIGHT_MAX_ERRORS")

    log_level: str = "INFO"

    @property
    def llm_available(self) -> bool:
        return self.llm_enabled and bool(self.openai_api_key and self.openai_api_key.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
