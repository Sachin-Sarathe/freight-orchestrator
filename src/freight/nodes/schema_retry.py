"""`trigger_mcp_schema_retry` target - graph-level, counted retry of MCP calls whose
payload failed schema validation.

Why graph-level and not a node RetryPolicy?
  * A RetryPolicy retry is invisible to state; this one is a checkpointed transition with a
    per-tool counter, an audit-log entry and an upper bound a human can see.
  * The decision is made by Node 4, the only node that sees both branches' outcomes.
  * Before retrying it re-lists the server's tools: if the tool vanished (server redeployed
    without it), retrying is pointless and we escalate immediately.

Barrier caveat: `add_edge([3A, 3B], auditor)` fires only when BOTH sources report, so a
branch fault re-runs BOTH branches (cheap, idempotent reads). A credit-ledger fault re-runs
only the auditor.
"""

from __future__ import annotations

from langgraph.runtime import Runtime
from langgraph.types import Command

from freight.context import FreightContext
from freight.models import ReviewStage, SchemaFault, Status, Violation
from freight.nodes.common import dump_violations, log_entry
from freight.nodes.sanctions import PARALLEL_BRANCHES
from freight.state import FreightState

NODE = "mcp_schema_retry"
DESTINATIONS = (*PARALLEL_BRANCHES, "financial_auditor", "human_review")


async def schema_retry_node(state: FreightState, runtime: Runtime[FreightContext]) -> Command:
    ctx = runtime.context
    branch_faults = [SchemaFault.model_validate(f) for f in (state.get("route_fault"), state.get("customs_fault")) if f]
    credit_fault = SchemaFault.model_validate(state["credit_fault"]) if state.get("credit_fault") else None
    tools = sorted({f.tool for f in branch_faults} | ({credit_fault.tool} if credit_fault else set()))

    advertised = set(await ctx.mcp.list_tools())
    if missing := [t for t in tools if t not in advertised]:
        v = Violation(code="MCP_TOOL_UNAVAILABLE", blocking=True,
                      message=f"MCP server no longer advertises {missing}; retry cannot succeed.")
        return Command(goto="human_review", update={
            "status": Status.PENDING_REVIEW.value, "review_stage": ReviewStage.SCHEMA.value,
            "violations": dump_violations([v]),
            "audit_log": [log_entry(NODE, "tool_missing", tools=missing)],
        })

    increments = {t: 1 for t in tools}
    retries = state.get("schema_retries") or {}
    goto = list(PARALLEL_BRANCHES) if branch_faults else "financial_auditor"
    return Command(goto=goto, update={
        "schema_retries": increments,  # merge_counts reducer adds these deltas
        "audit_log": [log_entry(NODE, "retrying", tools=tools, goto=goto,
                                attempt={t: retries.get(t, 0) + 1 for t in tools})],
    })
