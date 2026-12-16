"""Run-scoped dependencies injected via LangGraph's runtime context (never checkpointed)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from freight.llm import Extractor
from freight.mcp_client import MCPGateway
from freight.memory import PayloadStore


@dataclass
class FreightContext:
    mcp: MCPGateway
    extractor: Extractor
    payloads: PayloadStore
    today: date = field(default_factory=date.today)
    approval_threshold_usd: Decimal = Decimal("100000")
    # loop bounds / memory lifecycle
    max_schema_retries: int = 2
    max_review_rounds: int = 5
    routes_top_k: int = 3
    message_window: int = 12
