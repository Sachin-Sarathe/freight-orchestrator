from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage
from pydantic import ValidationError

from freight.models import ErrorKind, ErrorRecord, SchemaFault, Violation


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def log_entry(node: str, event: str, **detail: Any) -> dict[str, Any]:
    """One append-only audit-trail record. Values must be JSON-able."""
    return {"ts": now_iso(), "node": node, "event": event, **detail}


def dump_violations(violations: list[Violation]) -> list[dict[str, Any]]:
    return [v.model_dump(mode="json") for v in violations]


def error_update(node: str, kind: ErrorKind, message: str, *, tool: str | None = None,
                 attempt: int | None = None) -> dict[str, Any]:
    """State update for one structured error: ring-buffer record + lifetime counter."""
    record = ErrorRecord(ts=now_iso(), node=node, kind=kind, tool=tool, message=message[:300], attempt=attempt)
    return {"errors": [record.model_dump(mode="json")], "error_count": 1}


def schema_fault(node: str, tool: str, exc: ValidationError) -> SchemaFault:
    first = exc.errors(include_url=False)[:3]
    detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in first)
    return SchemaFault(node=node, tool=tool, error=f"{exc.error_count()} validation error(s): {detail}"[:300])


def note(node: str, text: str) -> AIMessage:
    """One-line agent note for the conversation channel. Never raw tool JSON."""
    return AIMessage(content=text[:300], name=node)
