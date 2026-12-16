"""Node 3A - Logistics Booking Agent (parallel branch).

Discovers lanes via MCP, then selects deterministically: drop lanes whose carrier
refuses the DG class or that miss the deadline, take the cheapest of the rest.

Memory: the raw `find_routes` payload is offloaded to the PayloadStore; state keeps
only the top-K feasible lanes, a rejection histogram and the payload ref.
Writes ONLY its own channels (see state.py); appends messages but never prunes.
"""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime
from pydantic import ValidationError

from freight.context import FreightContext
from freight.guardrails import evaluate_routes, pick_cheapest
from freight.mcp_client import ToolError
from freight.memory import project_routes
from freight.models import ErrorKind, RoutesPayload, ShipmentRequest
from freight.nodes.common import error_update, log_entry, note, schema_fault
from freight.state import FreightState

NODE = "logistics_agent"
TOOL = "find_routes"


async def logistics_node(state: FreightState, runtime: Runtime[FreightContext]) -> dict[str, Any]:
    ctx = runtime.context
    req = ShipmentRequest.model_validate(state["request"])
    log_start = log_entry(NODE, "started")
    empty = {"routes": [], "routes_summary": None, "routes_ref": None, "selected_route": None}
    try:
        raw = await ctx.mcp.call(TOOL, {
            "origin_country": req.origin_country,
            "destination_country": req.destination_country,
            "weight_kg": str(req.weight_kg),
        })
    except ToolError as exc:
        return empty | {"route_fault": None, "audit_log": [log_start, log_entry(NODE, "routing_failed")],
                        "messages": [note(NODE, "routing tool error")]} \
            | error_update(NODE, ErrorKind.TOOL, str(exc), tool=TOOL)

    ref = ctx.payloads.put(TOOL, raw)                       # offload BEFORE validating: keep the evidence
    try:
        lanes = RoutesPayload.model_validate(raw).routes
    except ValidationError as exc:
        fault = schema_fault(NODE, TOOL, exc)
        return empty | {
            "route_fault": fault.model_dump(),
            "payload_refs": [ref | {"node": NODE, "valid": False}],
            "audit_log": [log_start, log_entry(NODE, "schema_fault", tool=TOOL, ref=ref["ref"])],
            "messages": [note(NODE, f"{TOOL} payload failed schema validation")],
        } | error_update(NODE, ErrorKind.SCHEMA, fault.error, tool=TOOL)

    evaluated = evaluate_routes(lanes, req, ctx.today)
    chosen = pick_cheapest(evaluated)
    kept, summary = project_routes(evaluated, ctx.routes_top_k)
    return {
        "routes": [r.model_dump(mode="json") for r in kept],
        "routes_summary": summary,
        "routes_ref": ref["ref"],
        "selected_route": chosen.model_dump(mode="json") if chosen else None,
        "route_fault": None,
        "payload_refs": [ref | {"node": NODE, "valid": True}],
        "messages": [note(NODE, f"selected {chosen.lane_id} ({chosen.mode}, ${chosen.freight_cost_usd})"
                                f" from {summary['candidates']} candidates" if chosen
                          else f"no feasible lane among {summary['candidates']} candidates")],
        "audit_log": [log_start, log_entry(
            NODE, "route_selected" if chosen else "no_feasible_route",
            candidates=summary["candidates"], rejected=summary["rejected"],
            selected=chosen.lane_id if chosen else None, ref=ref["ref"],
        )],
    }
