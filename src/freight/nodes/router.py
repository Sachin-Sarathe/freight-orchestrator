"""Node 1 - Input Router & Segmenter.

LLM (or regex fallback) proposes structured fields; `validate_request` decides.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from freight.context import FreightContext
from freight.guardrails import apply_overrides, validate_request
from freight.memory import prune_messages
from freight.models import ExtractedRequest, ReviewStage, Status, Violation
from freight.nodes.common import dump_violations, log_entry, note
from freight.state import FreightState

NODE = "router"


async def router_node(state: FreightState, runtime: Runtime[FreightContext]) -> dict[str, Any]:
    ctx = runtime.context
    update: dict[str, Any] = {}
    new_messages = []

    if state.get("extracted"):
        extracted = ExtractedRequest.model_validate(state["extracted"])
        method = state.get("extraction_method", "cached")
    else:
        extracted = await ctx.extractor.extract(state["raw_request"], ctx.today)
        method = getattr(ctx.extractor, "last_used", ctx.extractor.name)
        update |= {"extracted": extracted.model_dump(mode="json"), "extraction_method": method}
        # Conversation channel: the client's words + a compact (non-null fields only) extraction.
        new_messages += [HumanMessage(content=state["raw_request"], name="client"),
                         note(NODE, f"extracted via {method}: "
                                    + json.dumps(extracted.model_dump(mode="json", exclude_none=True)))]

    try:
        effective = apply_overrides(extracted, state.get("field_overrides") or {})
        request, violations = validate_request(effective, ctx.today)
    except ValueError as exc:
        request, violations = None, [Violation(code="INVALID_OVERRIDE", message=str(exc))]

    codes = [v.code for v in violations]
    new_messages.append(note(NODE, f"validation failed: {codes}" if violations else "request validated"))
    update["messages"] = prune_messages(state.get("messages") or [], new_messages, ctx.message_window)

    if violations:
        return update | {
            "request": None,
            "status": Status.PENDING_REVIEW.value,
            "review_stage": ReviewStage.INTAKE.value,
            "violations": dump_violations(violations),
            "audit_log": [log_entry(NODE, "validation_failed", method=method,
                                    codes=codes)],
        }
    assert request is not None
    return update | {
        "request": request.model_dump(mode="json"),
        "status": Status.PARSED.value,
        "review_stage": None,
        "violations": [],
        "audit_log": [log_entry(NODE, "parsed", method=method, client_id=request.client_id,
                                lane=f"{request.origin_country}->{request.destination_country}",
                                dangerous_goods=request.is_dangerous_goods)],
    }


def route_after_router(state: FreightState) -> str:
    return "human_review" if state.get("status") == Status.PENDING_REVIEW else "sanctions_agent"
