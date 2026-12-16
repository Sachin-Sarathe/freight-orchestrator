from __future__ import annotations

import os

# Must precede any langgraph import (read at import time). Production posture: checkpoint
# loads may only revive allow-listed types (no arbitrary imports). Note it blocks silently,
# so leaks of non-JSON types are detected by `assert_plain_json` instead.
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import date
from pathlib import Path

import pytest

from freight.config import Settings
from freight.llm import RuleBasedExtractor
from freight.mcp_server.server import create_server
from freight.runner import Orchestrator, open_orchestrator

TODAY = date(2026, 12, 16)

BASE = (
    "Please ship 2,000 kg of flammable liquid (UN1993, class 3, HS code 3814.00) "
    "from Acme Manufacturing GmbH in Hamburg, Germany to {consignee} in {dest} by {deadline}. "
    "Declared value $50,000. Budget {budget}. Client {client}."
)


def request_text(consignee="Gulf Coast Chemicals Inc", dest="Houston, USA", deadline="Jan 30",
                 budget="$12,000", client="ACME-MFG") -> str:
    return BASE.format(consignee=consignee, dest=dest, deadline=deadline, budget=budget, client=client)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # _env_file=None: tests never read the developer's .env (no API key, no LLM calls).
    return Settings(_env_file=None).model_copy(update={
        "openai_api_key": None,
        "llm_enabled": False,
        "checkpoint_db": str(tmp_path / "checkpoints.db"),
        "bookings_db": str(tmp_path / "bookings.db"),
        "payload_db": str(tmp_path / "payloads.db"),
        "log_level": "WARNING",
    })


OrchFactory = Callable[..., AbstractAsyncContextManager[Orchestrator]]


@pytest.fixture
def orchestrator_factory(settings: Settings) -> OrchFactory:
    """Each call opens a FRESH orchestrator (new MCP session, new graph, new checkpointer
    connection) against the same SQLite files - i.e. simulates a process restart."""

    def factory(**overrides) -> AbstractAsyncContextManager[Orchestrator]:
        server = create_server(bookings_db=settings.bookings_db)  # real MCP server, in-process transport
        return open_orchestrator(settings.model_copy(update=overrides), server=server,
                                 extractor=RuleBasedExtractor(), today=TODAY)

    return factory


PLAIN = (str, int, float, bool, type(None))


def assert_plain_json(value, path="state"):
    """Checkpointed state must be *exactly* JSON types - no Enum (even StrEnum), Decimal, date or model.
    The one exemption is the `messages` channel, which holds LangChain message objects by design."""
    if path == "state" and isinstance(value, dict):
        value = {k: v for k, v in value.items() if k not in ("messages", "__interrupt__")}
    if isinstance(value, dict):
        for k, v in value.items():
            assert type(k) is str, f"{path}: non-str key {k!r}"
            assert_plain_json(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            assert_plain_json(v, f"{path}[{i}]")
    else:
        assert type(value) in PLAIN, f"{path} is {type(value).__name__}: {value!r}"
