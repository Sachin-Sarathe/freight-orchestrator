"""Node 2 - Global Sanctions Agent.

Runs before any logistics work. Confirmed matches are a hard stop that no LLM or
human can override inside this workflow; potential matches and screening outages
fail closed into human review.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END
from langgraph.runtime import Runtime
from pydantic import ValidationError

from freight.context import FreightContext
from freight.mcp_client import ToolError
from freight.memory import project_sanctions, prune_messages
from freight.models import ErrorKind, ReviewStage, SanctionsResult, ShipmentRequest, Status, Violation
from freight.nodes.common import dump_violations, error_update, log_entry, note
from freight.state import FreightState

NODE = "sanctions_agent"
PARALLEL_BRANCHES = ["logistics_agent", "compliance_agent"]


async def sanctions_node(state: FreightState, runtime: Runtime[FreightContext]) -> dict[str, Any]:
    req = ShipmentRequest.model_validate(state["request"])
    ctx = runtime.context
    try:
        raw = await ctx.mcp.call("screen_entities", {
            "parties": [req.shipper_name, req.consignee_name],
            "countries": [req.origin_country, req.destination_country],
        })
        ref = ctx.payloads.put("screen_entities", raw)
        result = SanctionsResult.model_validate(raw)
    except (ToolError, ValidationError) as exc:
        # Sanctions sits before the fan-out: no graph-level retry here. An outage OR a malformed
        # screening payload fails closed - the shipment can never proceed unscreened.
        kind = ErrorKind.SCHEMA if isinstance(exc, ValidationError) else ErrorKind.TOOL
        v = Violation(code="SANCTIONS_SCREENING_UNAVAILABLE", blocking=True,
                      message=f"Screening could not be completed ({kind}). Shipment cannot proceed unscreened.")
        return {"status": Status.PENDING_REVIEW.value, "review_stage": ReviewStage.SANCTIONS.value,
                "violations": dump_violations([v]),
                "messages": prune_messages(state.get("messages") or [],
                                           [note(NODE, f"screening unavailable ({kind})")], ctx.message_window),
                "audit_log": [log_entry(NODE, "screening_failed", kind=kind.value)]
                } | error_update(NODE, kind, str(exc), tool="screen_entities")

    entry = log_entry(NODE, result.outcome.lower(), list_version=result.list_version,
                      hits=[h.model_dump() for h in result.hits])
    base = {"sanctions": project_sanctions(result, ref["ref"]), "payload_refs": [ref | {"node": NODE}],
            "messages": prune_messages(state.get("messages") or [], [note(
                NODE, f"screening {result.outcome} against {result.list_version} ({len(result.hits)} hit(s))")],
                ctx.message_window),
            "audit_log": [entry]}

    if result.outcome == "CONFIRMED_MATCH":
        hits = "; ".join(f"{h.party} ~ {h.matched_name} [{h.list_name}]" for h in result.hits if h.status == "CONFIRMED")
        return base | {"status": Status.REJECTED.value, "review_stage": None,
                       "violations": dump_violations([Violation(code="SANCTIONS_CONFIRMED", blocking=True,
                                                                message=f"Denied party / embargo: {hits}")])}
    if result.outcome == "POTENTIAL_MATCH":
        hits = "; ".join(f"{h.party} ~ {h.matched_name} ({h.score:.2f}, {h.list_name})" for h in result.hits)
        return base | {"status": Status.PENDING_REVIEW.value, "review_stage": ReviewStage.SANCTIONS.value,
                       "violations": dump_violations([Violation(code="SANCTIONS_POTENTIAL_MATCH",
                                                                message=f"Possible watchlist match: {hits}")])}
    return base | {"status": Status.SCREENED.value, "review_stage": None, "violations": []}


def route_after_sanctions(state: FreightState) -> str | list[str]:
    status = state.get("status")
    if status == Status.REJECTED:
        return END
    if status == Status.PENDING_REVIEW:
        return "human_review"
    return PARALLEL_BRANCHES  # fan-out: 3A and 3B run in the same superstep
