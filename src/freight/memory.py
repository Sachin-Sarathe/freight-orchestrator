"""State memory lifecycle: keep graph state (and therefore any LLM context) small.

Three tiers
-----------
1. PayloadStore (this module)  - raw MCP JSON, content-addressed, write-once. Never in state.
2. Graph state / checkpoints   - typed *projections* of payloads + a `ref` to tier 1.
3. LLM context                 - `llm_view()`: a size-budgeted rendering of tier 2.

Lifecycle of a heavy tool payload:  ingest -> validate -> offload (ref) -> project (top-K +
histogram) -> rehydrate on demand (auditor substitution) -> compact at terminal state.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.messages import AnyMessage, RemoveMessage

from freight.models import RouteOption, SanctionsResult


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()


class PayloadStore:
    """Content-addressed SQLite blob store. Identical payloads dedupe to one row."""

    def __init__(self, path: str) -> None:
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS payloads (ref TEXT PRIMARY KEY, tool TEXT NOT NULL,"
            " bytes INTEGER NOT NULL, body BLOB NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self._db.commit()

    def put(self, tool: str, payload: Any) -> dict[str, Any]:
        body = _canonical(payload)
        ref = "sha256:" + hashlib.sha256(body).hexdigest()
        self._db.execute("INSERT OR IGNORE INTO payloads (ref, tool, bytes, body) VALUES (?, ?, ?, ?)",
                         (ref, tool, len(body), body))
        self._db.commit()
        return {"ref": ref, "tool": tool, "bytes": len(body)}

    def get(self, ref: str) -> Any:
        row = self._db.execute("SELECT body FROM payloads WHERE ref = ?", (ref,)).fetchone()
        if row is None:
            raise KeyError(ref)
        return json.loads(row[0])

    def close(self) -> None:
        self._db.close()


# --------------------------------------------------------------------------- projections


def project_routes(evaluated: Sequence[RouteOption], k: int) -> tuple[list[RouteOption], dict[str, Any]]:
    """Keep the K cheapest *feasible* lanes; summarise everything else as counts."""
    feasible = sorted((r for r in evaluated if r.rejection_code is None),
                      key=lambda r: (r.freight_cost_usd, r.transit_days, r.lane_id))
    summary = {
        "candidates": len(evaluated),
        "feasible": len(feasible),
        "kept": min(k, len(feasible)),
        "rejected": dict(Counter(r.rejection_code for r in evaluated if r.rejection_code)),
    }
    return feasible[:k], summary


def project_sanctions(result: SanctionsResult, ref: str) -> dict[str, Any]:
    return {"outcome": result.outcome, "hits": [h.model_dump() for h in result.hits],
            "list_version": result.list_version, "screened": len(result.screened_parties), "ref": ref}


# --------------------------------------------------------------------------- messages


def prune_messages(existing: Sequence[AnyMessage], incoming: Iterable[AnyMessage], keep: int) -> list[AnyMessage]:
    """Return an `add_messages` update that appends `incoming` and removes the oldest messages
    so at most `keep` remain. The first message (the client's original request) is pinned.

    Only call from nodes that run alone in their superstep (see state.py concurrency contract).
    """
    incoming = list(incoming)
    total = len(existing) + len(incoming)
    overflow = max(0, total - keep)
    to_remove = list(existing[1:])[:overflow]  # existing[0] is pinned
    return [RemoveMessage(id=m.id) for m in to_remove if m.id] + incoming


# --------------------------------------------------------------------------- LLM view


def llm_view(state: dict[str, Any], budget_chars: int = 2000) -> str:
    """Compact, budgeted JSON rendering of the decision-relevant state for any LLM call or a
    reviewer summary. Raw payloads, full candidate lists, the audit log and error history are
    never included; if the budget is still exceeded, lower-priority sections are dropped."""
    req = state.get("request") or {}
    audit = state.get("audit") or {}
    route = audit.get("selected_route") or state.get("selected_route") or {}
    sections: list[tuple[str, Any]] = [  # highest priority first
        ("status", state.get("status")),
        ("violations", [f"{v['code']}: {v['message']}" for v in state.get("violations") or []]),
        ("shipment", {k: req.get(k) for k in ("origin_country", "destination_country", "weight_kg",
                                               "un_number", "hazmat_class", "budget_usd", "deadline")}),
        ("route", {k: route.get(k) for k in ("lane_id", "mode", "carrier", "eta", "freight_cost_usd")}),
        ("cost", {"total_usd": audit.get("total_usd"), "costs": audit.get("costs")}),
        ("sanctions", (state.get("sanctions") or {}).get("outcome")),
        ("routes_summary", state.get("routes_summary")),
        ("recent_notes", [str(m.content)[:200] for m in (state.get("messages") or [])[-4:]]),
    ]
    view: dict[str, Any] = {}
    for key, value in sections:
        candidate = {**view, key: value}
        if len(json.dumps(candidate, default=str)) > budget_chars:
            break
        view = candidate
    return json.dumps(view, default=str)
