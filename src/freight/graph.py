r"""Execution graph.

    START -> router --(invalid)------------------------------> human_review
               |ok
               v
          sanctions_agent --(confirmed)--> END [REJECTED]
               |clear   \--(potential/outage)--------------> human_review
               +--------------------+                      (parallel fan-out)
               v                    v
        logistics_agent      compliance_agent
               +---------+----------+
                         v                                  (fan-in barrier)
                 financial_auditor --interrupt_for_human_override--> human_review (interrupt)
                   |          \--trigger_mcp_schema_retry--> mcp_schema_retry --> 3A+3B | auditor
                   |dispatch_approved                          approve -> booking
                   v                                           amend   -> router | 3A+3B | auditor | retry
                booking -> END                                 reject  -> END
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from freight.context import FreightContext
from freight.mcp_client import TransientToolError
from freight.nodes.auditor import auditor_node, route_after_audit
from freight.nodes.booking import booking_node
from freight.nodes.compliance import compliance_node
from freight.nodes.human_review import DESTINATIONS as REVIEW_DESTINATIONS
from freight.nodes.human_review import human_review_node
from freight.nodes.logistics import logistics_node
from freight.nodes.router import route_after_router, router_node
from freight.nodes.sanctions import PARALLEL_BRANCHES, route_after_sanctions, sanctions_node
from freight.nodes.schema_retry import DESTINATIONS as RETRY_DESTINATIONS
from freight.nodes.schema_retry import schema_retry_node
from freight.state import FreightState

# Only transport-level failures are retried. Business errors (ToolError) are
# deterministic and handled inside the node; guard errors must never be retried.
MCP_RETRY = RetryPolicy(max_attempts=3, initial_interval=0.5, backoff_factor=2.0, retry_on=TransientToolError)


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    g = StateGraph(FreightState, context_schema=FreightContext)

    g.add_node("router", router_node)                                            # 1
    g.add_node("sanctions_agent", sanctions_node, retry_policy=MCP_RETRY)        # 2
    g.add_node("logistics_agent", logistics_node, retry_policy=MCP_RETRY)        # 3A
    g.add_node("compliance_agent", compliance_node, retry_policy=MCP_RETRY)      # 3B
    g.add_node("financial_auditor", auditor_node, retry_policy=MCP_RETRY)        # 4
    g.add_node("human_review", human_review_node, destinations=REVIEW_DESTINATIONS)  # 5
    g.add_node("mcp_schema_retry", schema_retry_node, destinations=RETRY_DESTINATIONS, retry_policy=MCP_RETRY)
    g.add_node("booking", booking_node, retry_policy=MCP_RETRY)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_after_router, ["sanctions_agent", "human_review"])
    g.add_conditional_edges("sanctions_agent", route_after_sanctions, [*PARALLEL_BRANCHES, "human_review", END])
    g.add_edge(PARALLEL_BRANCHES, "financial_auditor")  # fan-in: waits for BOTH 3A and 3B
    g.add_conditional_edges("financial_auditor", route_after_audit, {
        "dispatch_approved": "booking",
        "trigger_mcp_schema_retry": "mcp_schema_retry",
        "interrupt_for_human_override": "human_review",
    })
    g.add_edge("booking", END)
    # human_review and mcp_schema_retry route themselves via Command(goto=...)

    return g.compile(checkpointer=checkpointer)
