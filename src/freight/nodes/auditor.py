"""Node 4 - Financial Auditor & Synthesizer (fan-in barrier).

Wired with `add_edge(["logistics_agent", "compliance_agent"], "financial_auditor")`,
so LangGraph schedules it only after BOTH branches finished in the current run.

Responsibilities, in order:
  0. Data integrity. Collect schema faults from 3A, 3B and its own credit-ledger call. If any
     exist, the audit is NOT computed on partial data. With retry budget left, status becomes
     SCHEMA_FAULT (-> trigger_mcp_schema_retry); otherwise a blocking MCP_SCHEMA_INVALID
     violation is raised for a human (-> interrupt_for_human_override).
  1. Reconcile the branches: if 3A's lane is prohibited by 3B's DG mode rules, substitute the
     cheapest compliant lane - first from the top-K in state, then by rehydrating the full
     candidate list from the PayloadStore.
  2. Landed cost in Decimal: freight + DG surcharge + duty + import tax.
  3. Every financial guardrail, using the live credit position.

The routing function is a pure mapping from the status this node wrote to a path name;
all retry-vs-escalate policy lives here, where the retry budget (runtime context) is known.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from langgraph.runtime import Runtime
from pydantic import ValidationError

from freight import guardrails as g
from freight.context import FreightContext
from freight.mcp_client import ToolError
from freight.memory import PayloadStore, prune_messages
from freight.models import (
    AuditResult,
    CostBreakdown,
    CreditPosition,
    CustomsAssessment,
    ErrorKind,
    ReviewStage,
    RouteOption,
    RoutesPayload,
    SchemaFault,
    ShipmentRequest,
    Status,
    Violation,
)
from freight.nodes.common import dump_violations, error_update, log_entry, note, schema_fault
from freight.state import FreightState

NODE = "financial_auditor"
ZERO = Decimal("0")

AuditPath = Literal["dispatch_approved", "trigger_mcp_schema_retry", "interrupt_for_human_override"]


def reconcile_route(
    route: RouteOption | None, top_k: list[RouteOption], customs: CustomsAssessment, req: ShipmentRequest,
    ctx: FreightContext, payloads: PayloadStore, routes_ref: str | None,
) -> tuple[RouteOption | None, str | None]:
    """Returns (route, substitution source) where source is None | 'top_k' | 'rehydrated'."""
    if route is None or not customs.dg_applicable or route.mode in customs.dg_allowed_modes:
        return route, None

    def best(candidates: list[RouteOption]) -> RouteOption | None:
        reset = [r.model_copy(update={"rejection_reason": None, "rejection_code": None}) for r in candidates]
        return g.pick_cheapest(g.evaluate_routes(reset, req, ctx.today, customs.dg_allowed_modes))

    if alt := best(top_k):
        return alt, "top_k"
    if routes_ref:  # rehydrate tier-1 memory only when the compact projection is insufficient
        full = RoutesPayload.model_validate(payloads.get(routes_ref)).routes
        if alt := best(full):
            return alt, "rehydrated"
    return route, None


async def auditor_node(state: FreightState, runtime: Runtime[FreightContext]) -> dict[str, Any]:
    ctx = runtime.context
    req = ShipmentRequest.model_validate(state["request"])
    passes = (state.get("audit_passes") or 0) + 1
    update: dict[str, Any] = {"audit_passes": passes}

    # ---- 0. data integrity ---------------------------------------------------------------
    credit: CreditPosition | None = None
    credit_fault: SchemaFault | None = None
    try:
        raw_credit = await ctx.mcp.call("get_credit_position", {"client_id": req.client_id})
        credit = CreditPosition.model_validate(raw_credit)
    except ValidationError as exc:
        credit_fault = schema_fault(NODE, "get_credit_position", exc)
        update |= error_update(NODE, ErrorKind.SCHEMA, credit_fault.error, tool="get_credit_position")
    except ToolError as exc:
        update |= error_update(NODE, ErrorKind.TOOL, str(exc), tool="get_credit_position")
    update["credit_fault"] = credit_fault.model_dump() if credit_fault else None

    faults = [SchemaFault.model_validate(f) for f in (state.get("route_fault"), state.get("customs_fault")) if f]
    faults += [credit_fault] if credit_fault else []
    if faults:
        retries = state.get("schema_retries") or {}
        exhausted = sorted({f.tool for f in faults if retries.get(f.tool, 0) >= ctx.max_schema_retries})
        tools = sorted({f.tool for f in faults})
        if not exhausted:
            return update | {
                "status": Status.SCHEMA_FAULT.value, "review_stage": None, "violations": [],
                "messages": prune_messages(state.get("messages") or [],
                                           [note(NODE, f"schema fault in {tools}; retrying")], ctx.message_window),
                "audit_log": [log_entry(NODE, "schema_fault", tools=tools, retries=retries, audit_pass=passes)],
            }
        v = Violation(code="MCP_SCHEMA_INVALID", blocking=True,
                      message=f"{exhausted} returned invalid payloads after {ctx.max_schema_retries} retries: "
                              + " | ".join(f.error for f in faults))
        return update | {
            "status": Status.PENDING_REVIEW.value, "review_stage": ReviewStage.SCHEMA.value,
            "violations": dump_violations([v]),
            "messages": prune_messages(state.get("messages") or [],
                                       [note(NODE, f"schema retries exhausted for {exhausted}")], ctx.message_window),
            "audit_log": [log_entry(NODE, "schema_retries_exhausted", tools=exhausted, audit_pass=passes)],
        }

    # ---- 1. reconcile branches -----------------------------------------------------------
    violations: list[Violation] = []
    route = RouteOption.model_validate(state["selected_route"]) if state.get("selected_route") else None
    top_k = [RouteOption.model_validate(r) for r in state.get("routes") or []]
    if state.get("customs") is None:
        customs = CustomsAssessment(hs_code=req.hs_code, duty_rate=ZERO, duty_usd=ZERO,
                                    import_tax_rate=ZERO, import_tax_usd=ZERO)
        violations.append(Violation(code="COMPLIANCE_ASSESSMENT_MISSING", blocking=True,
                                    message="Customs/DG assessment unavailable; landed cost cannot be certified."))
    else:
        customs = CustomsAssessment.model_validate(state["customs"])
    route, substitution = reconcile_route(route, top_k, customs, req, ctx, ctx.payloads, state.get("routes_ref"))

    violations += g.check_route_present(route)
    violations += g.check_dg_mode_compatibility(route, customs)
    violations += g.check_deadline(route, req.deadline)
    violations += customs.dg_violations

    # ---- 2. landed cost ------------------------------------------------------------------
    costs = CostBreakdown(
        freight_usd=route.freight_cost_usd if route else ZERO,
        dg_surcharge_usd=customs.dg_surcharge_usd,
        duty_usd=customs.duty_usd,
        import_tax_usd=customs.import_tax_usd,
    )
    total = costs.total_usd

    # ---- 3. financial guardrails ---------------------------------------------------------
    if credit is None:  # ToolError above
        credit = CreditPosition(client_id=req.client_id, status="UNKNOWN", credit_limit_usd=ZERO, utilised_usd=ZERO)
        violations.append(Violation(code="CREDIT_LEDGER_UNAVAILABLE", blocking=True,
                                    message="Credit ledger unavailable; cannot certify available credit."))
    violations += g.check_budget(total, req.budget_usd)
    violations += g.check_credit(total, credit)
    violations += g.check_approval_threshold(total, ctx.approval_threshold_usd)

    audit = AuditResult(costs=costs, total_usd=total, budget_usd=req.budget_usd,
                        credit_available_usd=credit.available_usd, selected_route=route,
                        route_substituted=substitution is not None, violations=violations)
    update |= {
        "audit": audit.model_dump(mode="json"),
        "violations": dump_violations(violations),
        "messages": prune_messages(state.get("messages") or [], [note(
            NODE, f"landed cost ${total} vs budget ${req.budget_usd}; "
                  + ("passed" if audit.passed else f"violations {[v.code for v in violations]}"))],
            ctx.message_window),
        "audit_log": [log_entry(
            NODE, "audit_passed" if audit.passed else "audit_failed", audit_pass=passes,
            total_usd=str(total), budget_usd=str(req.budget_usd), credit_available_usd=str(credit.available_usd),
            lane=route.lane_id if route else None, route_substitution=substitution,
            violations=[v.code for v in violations],
        )],
    }
    if substitution:
        update["selected_route"] = route.model_dump(mode="json") if route else None
    if audit.passed:
        return update | {"status": Status.AUDITED.value, "review_stage": None}
    return update | {"status": Status.PENDING_REVIEW.value, "review_stage": ReviewStage.AUDIT.value}


def route_after_audit(state: FreightState) -> AuditPath:
    """Conditional edge after Node 4. Pure function of the status Node 4 just wrote.
    Anything unexpected fails closed to a human - never to booking."""
    match state.get("status"):
        case Status.AUDITED:
            return "dispatch_approved"
        case Status.SCHEMA_FAULT:
            return "trigger_mcp_schema_retry"
        case _:
            return "interrupt_for_human_override"
