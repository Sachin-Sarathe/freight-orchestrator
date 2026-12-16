"""Node 3B - Compliance & Customs Agent (parallel branch).

Duties/import tax via MCP `calculate_duties`; for dangerous goods also
`check_dangerous_goods` (authoritative class, allowed modes, surcharge, documents).
Writes ONLY `customs` / `customs_fault` (+ reducer channels). It cannot see 3A's route;
the mode-vs-DG reconciliation happens at the fan-in (Node 4).
"""

from __future__ import annotations

import asyncio
from typing import Any

from langgraph.runtime import Runtime
from pydantic import ValidationError

from freight.context import FreightContext
from freight.mcp_client import ToolError
from freight.models import CustomsAssessment, DangerousGoodsPayload, DutiesPayload, ErrorKind, ShipmentRequest
from freight.nodes.common import error_update, log_entry, note, schema_fault
from freight.state import FreightState

NODE = "compliance_agent"


async def compliance_node(state: FreightState, runtime: Runtime[FreightContext]) -> dict[str, Any]:
    ctx = runtime.context
    req = ShipmentRequest.model_validate(state["request"])
    log_start = log_entry(NODE, "started")

    duty_call = ctx.mcp.call("calculate_duties", {
        "hs_code": req.hs_code,
        "destination_country": req.destination_country,
        "declared_value_usd": str(req.declared_value_usd),
    })
    dg_call = (ctx.mcp.call("check_dangerous_goods", {
        "un_number": req.un_number, "declared_class": req.hazmat_class, "weight_kg": str(req.weight_kg),
    }) if req.is_dangerous_goods else None)

    try:
        if dg_call is not None:
            duties_raw, dg_raw = await asyncio.gather(duty_call, dg_call)
        else:
            duties_raw, dg_raw = await duty_call, None
    except ToolError as exc:
        return {"customs": None, "customs_fault": None, "messages": [note(NODE, "customs tool error")],
                "audit_log": [log_start, log_entry(NODE, "assessment_failed")]} \
            | error_update(NODE, ErrorKind.TOOL, str(exc))

    refs = [ctx.payloads.put("calculate_duties", duties_raw)]
    if dg_raw is not None:
        refs.append(ctx.payloads.put("check_dangerous_goods", dg_raw))

    # Validate each envelope separately so the fault names the tool that broke its contract.
    tool = "calculate_duties"
    try:
        duties = DutiesPayload.model_validate(duties_raw)
        tool = "check_dangerous_goods"
        dg = DangerousGoodsPayload.model_validate(dg_raw) if dg_raw is not None else None
    except ValidationError as exc:
        fault = schema_fault(NODE, tool, exc)
        return {"customs": None, "customs_fault": fault.model_dump(),
                "payload_refs": [r | {"node": NODE} for r in refs],
                "messages": [note(NODE, f"{tool} payload failed schema validation")],
                "audit_log": [log_start, log_entry(NODE, "schema_fault", tool=tool)]} \
            | error_update(NODE, ErrorKind.SCHEMA, fault.error, tool=tool)

    assessment = CustomsAssessment(
        hs_code=duties.hs_code, duty_rate=duties.duty_rate, duty_usd=duties.duty_usd,
        import_tax_rate=duties.import_tax_rate, import_tax_usd=duties.import_tax_usd,
        **({} if dg is None else {
            "dg_applicable": True, "dg_class": dg.dg_class, "dg_allowed_modes": dg.allowed_modes,
            "dg_surcharge_usd": dg.surcharge_usd, "required_documents": dg.required_documents,
            "dg_violations": dg.violations,
        }),
    )
    return {
        "customs": assessment.model_dump(mode="json"),
        "customs_fault": None,
        "payload_refs": [r | {"node": NODE} for r in refs],
        "messages": [note(NODE, f"duty ${assessment.duty_usd}, tax ${assessment.import_tax_usd}"
                                + (f", DG class {assessment.dg_class} modes "
                                   f"{[str(m) for m in assessment.dg_allowed_modes]}" if dg else ""))],
        "audit_log": [log_start, log_entry(
            NODE, "assessed", duty_usd=str(assessment.duty_usd), import_tax_usd=str(assessment.import_tax_usd),
            dg_class=assessment.dg_class, dg_allowed_modes=[str(m) for m in assessment.dg_allowed_modes],
            dg_violations=[v.code for v in assessment.dg_violations],
        )],
    }
