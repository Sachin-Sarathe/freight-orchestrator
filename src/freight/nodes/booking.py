"""Booking commit - the only node with an external financial side effect.

Reached only via (a) a clean audit or (b) an explicit human approval; the guard
below re-checks that invariant rather than trusting the edge. The idempotency
key is derived from the thread id, so a retry (RetryPolicy) or a replay after a
crash/resume returns the original booking instead of creating a second one.
"""

from __future__ import annotations

import hashlib
from typing import Any

from langgraph.config import get_config
from langgraph.runtime import Runtime

from freight.context import FreightContext
from freight.memory import prune_messages
from freight.models import AuditResult, Booking, ShipmentRequest, Status
from freight.nodes.common import log_entry, note
from freight.state import FreightState

NODE = "booking"


class BookingGuardError(RuntimeError):
    pass


def idempotency_key(thread_id: str) -> str:
    return "freight-" + hashlib.sha256(thread_id.encode()).hexdigest()[:24]


async def booking_node(state: FreightState, runtime: Runtime[FreightContext]) -> dict[str, Any]:
    status = state.get("status")
    audit = AuditResult.model_validate(state["audit"]) if state.get("audit") else None
    if audit is None or audit.selected_route is None:
        raise BookingGuardError("Refusing to book without an audited route.")
    if not ((status == Status.AUDITED and audit.passed) or status == Status.APPROVED):
        raise BookingGuardError(f"Refusing to book in status {status} with open violations.")

    req = ShipmentRequest.model_validate(state["request"])
    key = idempotency_key(get_config()["configurable"]["thread_id"])
    route = audit.selected_route
    booking = Booking.model_validate(await runtime.context.mcp.call("create_booking", {
        "idempotency_key": key, "client_id": req.client_id, "lane_id": route.lane_id,
        "carrier": route.carrier, "total_usd": str(audit.total_usd),
    }))
    return {
        "booking": booking.model_dump(mode="json"),
        "status": Status.BOOKED.value,
        # Terminal compaction: the decision is made, so drop the top-K candidates from state.
        # `routes_ref` + `routes_summary` remain, so the full list is still recoverable for audit.
        "routes": [],
        "messages": prune_messages(state.get("messages") or [], [note(
            NODE, f"booked {booking.booking_ref} on {booking.lane_id} for ${booking.total_usd}")],
            runtime.context.message_window),
        "audit_log": [log_entry(NODE, "booked" if booking.created else "booking_replayed",
                                booking_ref=booking.booking_ref, lane=booking.lane_id,
                                total_usd=str(booking.total_usd))],
    }
