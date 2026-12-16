"""Graph state (the "AgentState") and its reducers.

Channel kinds
-------------
* Overwrite (no reducer)  - last writer wins; at most ONE writer per superstep.
* `add_messages`          - LLM conversation channel; append / update-by-id / RemoveMessage.
* `operator.add`          - append-only lists (audit trail, decisions) and the lifetime error count.
* `bounded_errors`        - error history as a ring buffer of the last N structured records.
* `merge_counts`          - per-key loop counters; parallel increments are summed, RESET clears.

Concurrency contract for the parallel fan-out (3A / 3B run in the same superstep):
  * 3A (logistics) writes only `routes`, `routes_summary`, `routes_ref`, `selected_route`, `route_fault`.
  * 3B (compliance) writes only `customs`, `customs_fault`.
  * Both may write the reducer channels above.
  * Neither writes `status`, and neither PRUNES messages (two RemoveMessage ops for the same id
    in one superstep would fail) - pruning happens only in sequential nodes.
  LangGraph raises `InvalidUpdateError` if two nodes in one superstep write the same
  overwrite channel, so the contract is enforced, not just convention.

Memory contract: every value except `messages` is plain JSON (str/int/float/bool/None/list/dict).
Raw MCP payloads never enter state - only projections plus a reference into the PayloadStore
(see memory.py).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

from freight.config import get_settings

RESET = "__reset__"


def merge_counts(left: dict[str, int] | None, right: dict[str, int] | None) -> dict[str, int]:
    """Counter reducer. Updates are *deltas* summed per key, so 3A and 3B may both increment
    in the same superstep. An update containing RESET clears all counters first."""
    right = right or {}
    merged = {} if RESET in right else dict(left or {})
    for key, delta in right.items():
        if key != RESET:
            merged[key] = merged.get(key, 0) + delta
    return merged


def make_bounded_errors(max_records: int):
    def bounded_errors(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
        """Ring buffer: keep only the most recent `max_records` structured error records.
        The lifetime total lives in `error_count` so truncation never hides how many occurred."""
        return ((left or []) + (right or []))[-max_records:]

    bounded_errors.max_records = max_records  # type: ignore[attr-defined]
    return bounded_errors


bounded_errors = make_bounded_errors(get_settings().max_errors)


class FreightState(TypedDict, total=False):
    # ---- Node 1: intake ---------------------------------------------------------------
    raw_request: str
    extraction_method: str
    extracted: dict[str, Any] | None          # cached LLM output: amendments never re-bill the LLM
    request: dict[str, Any] | None            # validated ShipmentRequest
    field_overrides: dict[str, str]

    # ---- LLM conversation channel (only non-JSON channel; LangChain messages) ---------
    messages: Annotated[list[AnyMessage], add_messages]

    # ---- Node 2 -----------------------------------------------------------------------
    sanctions: dict[str, Any] | None          # projection: outcome, hits, list_version, ref

    # ---- Node 3A (sole writer) --------------------------------------------------------
    routes: list[dict[str, Any]]              # top-K evaluated lanes only
    routes_summary: dict[str, Any] | None     # candidate counts + rejection histogram
    routes_ref: str | None                    # PayloadStore key of the full raw find_routes payload
    selected_route: dict[str, Any] | None
    route_fault: dict[str, Any] | None        # SchemaFault, None when the last call validated

    # ---- Node 3B (sole writer) --------------------------------------------------------
    customs: dict[str, Any] | None
    customs_fault: dict[str, Any] | None

    # ---- Node 4 -----------------------------------------------------------------------
    audit: dict[str, Any] | None
    credit_fault: dict[str, Any] | None

    # ---- Review / outcome -------------------------------------------------------------
    violations: list[dict[str, Any]]          # open violations for the current review stage
    review_stage: str | None
    human_decisions: Annotated[list[dict[str, Any]], operator.add]
    booking: dict[str, Any] | None
    status: str

    # ---- Loop counters ----------------------------------------------------------------
    schema_retries: Annotated[dict[str, int], merge_counts]   # per MCP tool
    audit_passes: int                                         # sole writer: Node 4
    review_rounds: int                                        # sole writer: Node 5

    # ---- History ----------------------------------------------------------------------
    payload_refs: Annotated[list[dict[str, Any]], operator.add]  # every raw payload offloaded
    audit_log: Annotated[list[dict[str, Any]], operator.add]     # compliance record, never pruned
    errors: Annotated[list[dict[str, Any]], bounded_errors]      # ErrorRecord ring buffer
    error_count: Annotated[int, operator.add]                    # lifetime total
