"""Node 5 - Human-in-the-Loop.

`interrupt()` pauses the graph; the checkpointer has already persisted state, so the
process can exit and a reviewer can resume hours later (even from another process)
with `Command(resume={...})`.

The human's input is itself guarded: it is schema-validated, and the allowed
actions depend on the stage and on whether any violation is *blocking* (e.g. a
human may approve an over-budget shipment, but never a DG mode conflict or an
account on credit hold - those can only be amended or rejected).
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from freight.context import FreightContext
from freight.memory import llm_view, prune_messages
from freight.models import HumanDecision, ReviewStage, ShipmentRequest, Status, Violation
from freight.nodes.common import dump_violations, log_entry, note
from freight.state import RESET
from freight.nodes.sanctions import PARALLEL_BRANCHES
from freight.state import FreightState

NODE = "human_review"
DESTINATIONS = ("router", "sanctions_agent", *PARALLEL_BRANCHES, "financial_auditor", "mcp_schema_retry",
                "booking", END)


def allowed_actions(stage: str, violations: list[Violation]) -> list[str]:
    blocking = any(v.blocking for v in violations)
    if stage == ReviewStage.INTAKE:
        return ["amend", "reject"]
    return ["amend", "reject"] if blocking else ["approve", "amend", "reject"]


def _review_payload(state: FreightState, stage: str, violations: list[Violation]) -> dict[str, Any]:
    return {
        "stage": stage,
        "violations": [v.model_dump(mode="json") for v in violations],
        "allowed_actions": allowed_actions(stage, violations),
        "request": state.get("request") or state.get("extracted"),
        "audit": state.get("audit"),
        "sanctions": state.get("sanctions"),
        "summary": llm_view(dict(state), budget_chars=1500),  # budgeted view for a UI or an LLM explainer
        "review_round": (state.get("review_rounds") or 0) + 1,
        "resume_schema": HumanDecision.model_json_schema(),
    }


def human_review_node(state: FreightState, runtime: Runtime[FreightContext]) -> Command:
    ctx = runtime.context
    stage = str(state.get("review_stage") or ReviewStage.AUDIT.value)
    violations = [Violation.model_validate(v) for v in state.get("violations") or []]
    rounds = state.get("review_rounds") or 0

    # Loop bound. Checked BEFORE interrupt(): this code re-runs on every resume, so it must be pure.
    if rounds >= ctx.max_review_rounds:
        v = Violation(code="REVIEW_LOOP_LIMIT", blocking=True,
                      message=f"No valid resolution after {rounds} review rounds; auto-rejected.")
        return Command(goto=END, update={
            "status": Status.REJECTED.value, "violations": dump_violations([*violations, v]),
            "messages": prune_messages(state.get("messages") or [], [note(NODE, "review loop limit reached")],
                                       ctx.message_window),
            "audit_log": [log_entry(NODE, "review_loop_limit", rounds=rounds)],
        })

    raw = interrupt(_review_payload(state, stage, violations))  # <-- graph pauses here
    counted = {"review_rounds": rounds + 1}  # every human input counts, valid or not

    try:
        decision = HumanDecision.model_validate(raw)
    except ValidationError as exc:
        return _reprompt(f"Invalid decision payload: {exc.errors(include_url=False)}", counted)
    if decision.action not in allowed_actions(stage, violations):
        return _reprompt(f"Action '{decision.action}' not permitted at stage '{stage}' "
                         f"with violations {[v.code for v in violations]}.", counted)
    if decision.new_deadline is not None and decision.new_deadline <= ctx.today:
        return _reprompt(f"new_deadline {decision.new_deadline} is not in the future.", counted)

    record = {"stage": stage, **decision.model_dump(mode="json")}
    log = log_entry(NODE, f"decision_{decision.action}", stage=stage, reviewer=decision.reviewer,
                    justification=decision.justification, overridden=[v.code for v in violations])
    base = counted | {
        "human_decisions": [record], "audit_log": [log],
        "messages": prune_messages(state.get("messages") or [], [note(
            NODE, f"{decision.reviewer} chose {decision.action} at {stage}: {decision.justification}")],
            ctx.message_window),
    }

    if decision.action == "reject":
        return Command(goto=END, update=base | {"status": Status.REJECTED.value})

    if decision.action == "approve":
        if stage == ReviewStage.SANCTIONS:  # compliance officer cleared a false positive
            return Command(goto=list(PARALLEL_BRANCHES),
                           update=base | {"status": Status.SCREENED.value, "violations": [], "review_stage": None})
        return Command(goto="booking", update=base | {"status": Status.APPROVED.value, "review_stage": None})

    # amend
    if stage == ReviewStage.SCHEMA:
        # e.g. the provider fixed its API: grant a fresh retry budget and try again
        return Command(goto="mcp_schema_retry",
                       update=base | {"schema_retries": {RESET: 1}, "review_stage": None})

    if stage in (ReviewStage.INTAKE, ReviewStage.SANCTIONS):
        overrides = dict(state.get("field_overrides") or {}) | decision.field_overrides
        if decision.new_budget_usd is not None:
            overrides["budget_usd"] = str(decision.new_budget_usd)
        if decision.new_deadline is not None:
            overrides["deadline"] = decision.new_deadline.isoformat()
        return Command(goto="router", update=base | {"field_overrides": overrides, "review_stage": None})

    # audit-stage amend: update the validated request and recompute only what changed
    if decision.field_overrides:
        return _reprompt("field_overrides are only accepted at the intake/sanctions stages.", counted)
    req = ShipmentRequest.model_validate(state["request"])
    changes: dict[str, Any] = {}
    if decision.new_budget_usd is not None:
        changes["budget_usd"] = decision.new_budget_usd
    if decision.new_deadline is not None:
        changes["deadline"] = decision.new_deadline
    new_req = req.model_copy(update=changes).model_dump(mode="json")
    update = base | {"request": new_req, "review_stage": None}
    if decision.new_deadline is not None:  # lanes and ETAs must be re-evaluated
        return Command(goto=list(PARALLEL_BRANCHES), update=update)
    return Command(goto="financial_auditor", update=update)  # e.g. new budget, or credit limit raised


def _reprompt(reason: str, counted: dict[str, Any]) -> Command:
    return Command(goto=NODE, update=counted | {"audit_log": [log_entry(NODE, "decision_refused", reason=reason)]})
