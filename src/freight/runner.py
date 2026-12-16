"""Wiring for a run: settings -> MCP gateway -> extractor -> checkpointer -> graph."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from mcp import StdioServerParameters
from mcp.server.mcpserver import MCPServer

from freight.config import Settings, get_settings
from freight.context import FreightContext
from freight.graph import build_graph
from freight.llm import Extractor, get_extractor
from freight.mcp_client import MCPGateway, stdio_params
from freight.memory import PayloadStore
from freight.models import HumanDecision, Status


@dataclass
class Orchestrator:
    graph: CompiledStateGraph
    context: FreightContext
    recursion_limit: int = 60

    def _config(self, thread_id: str) -> dict[str, Any]:
        # recursion_limit: superstep ceiling per invocation - the last-resort loop backstop.
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.recursion_limit}

    async def submit(self, text: str, thread_id: str) -> dict[str, Any]:
        state = await self.graph.aget_state(self._config(thread_id))
        if state.values:
            raise ValueError(f"Thread {thread_id!r} already exists; use resume or a new thread id.")
        return await self.graph.ainvoke({"raw_request": text, "status": Status.RECEIVED.value},
                                        self._config(thread_id), context=self.context)

    async def resume(self, thread_id: str, decision: HumanDecision | dict[str, Any]) -> dict[str, Any]:
        state = await self.graph.aget_state(self._config(thread_id))
        if not state.interrupts:
            raise ValueError(f"Thread {thread_id!r} is not waiting for human review.")
        payload = decision.model_dump(mode="json") if isinstance(decision, HumanDecision) else decision
        return await self.graph.ainvoke(Command(resume=payload), self._config(thread_id), context=self.context)

    async def snapshot(self, thread_id: str) -> dict[str, Any]:
        state = await self.graph.aget_state(self._config(thread_id))
        return {"values": state.values, "next": list(state.next),
                "interrupts": [i.value for i in state.interrupts]}


@asynccontextmanager
async def open_orchestrator(
    settings: Settings | None = None,
    *,
    server: MCPServer | StdioServerParameters | None = None,
    extractor: Extractor | None = None,
    today: date | None = None,
) -> AsyncIterator[Orchestrator]:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)
    async with (
        MCPGateway(server or stdio_params(settings.bookings_db), settings.mcp_timeout_seconds) as gateway,
        AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as saver,
    ):
        payloads = PayloadStore(settings.payload_db)
        ctx = FreightContext(
            mcp=gateway,
            extractor=extractor or get_extractor(settings),
            payloads=payloads,
            today=today or date.today(),
            approval_threshold_usd=settings.approval_threshold_usd,
            max_schema_retries=settings.max_schema_retries,
            max_review_rounds=settings.max_review_rounds,
            routes_top_k=settings.routes_top_k,
            message_window=settings.message_window,
        )
        try:
            yield Orchestrator(build_graph(saver), ctx, settings.recursion_limit)
        finally:
            payloads.close()
