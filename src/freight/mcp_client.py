"""MCP client gateway used by every agent node.

One `MCPGateway` wraps one MCP `Client` session for the lifetime of a graph run. The
same session is safely shared by the parallel 3A/3B branches (MCP multiplexes
concurrent requests by JSON-RPC id).

The gateway reaches nodes through LangGraph's runtime context (see `context.py`), so
tests connect it in-process to the real `MCPServer` object while the CLI launches the
server as a stdio subprocess. The protocol path is identical.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

log = logging.getLogger(__name__)


class ToolError(Exception):
    """The tool ran and reported an error. Not retried: retrying will not change the answer."""


class TransientToolError(Exception):
    """Timeout / transport failure. Retried by the node's RetryPolicy."""


def stdio_params(bookings_db: str | None = None) -> StdioServerParameters:
    env = {k: v for k, v in os.environ.items() if k.startswith(("FREIGHT_", "PATH", "HOME", "PYTHON"))}
    if bookings_db:
        env["FREIGHT_BOOKINGS_DB"] = bookings_db
    return StdioServerParameters(command=sys.executable, args=["-m", "freight.mcp_server.server"], env=env)


class MCPGateway:
    def __init__(self, server: MCPServer | StdioServerParameters, timeout_seconds: float = 10.0) -> None:
        self._server = server
        self._timeout = timeout_seconds
        self._client: Client | None = None
        self.calls: list[str] = []  # tool names in call order (observability + tests)

    async def __aenter__(self) -> MCPGateway:
        self._client = Client(self._server, read_timeout_seconds=self._timeout)
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client is not None:
            await self._client.__aexit__(*exc)
            self._client = None

    async def list_tools(self) -> list[str]:
        assert self._client is not None, "gateway not connected"
        return [t.name for t in (await self._client.list_tools()).tools]

    async def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("MCPGateway used outside its async context")
        self.calls.append(tool)
        try:
            result = await asyncio.wait_for(self._client.call_tool(tool, arguments), self._timeout)
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise TransientToolError(f"{tool}: {exc!r}") from exc
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            raise ToolError(f"{tool} failed: {text}")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ToolError(f"{tool} returned non-JSON payload: {text[:200]}") from exc
        if not isinstance(payload, dict):
            raise ToolError(f"{tool} returned {type(payload).__name__}, expected a JSON object")
        return payload
