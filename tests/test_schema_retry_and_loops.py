"""Node 4 routing: dispatch_approved / trigger_mcp_schema_retry / interrupt_for_human_override,
plus loop bounds. MCP faults are injected by wrapping the real gateway's `call`."""

from __future__ import annotations

from collections import Counter

from freight.graph import build_graph
from freight.models import Status
from freight.nodes.auditor import route_after_audit

from .conftest import request_text
from .test_graph import approve, codes, interrupt_payload

MALFORMED = {
    "find_routes": {"routes": [{"lane_id": "BROKEN", "mode": "TELEPORT"}]},
    "get_credit_position": {"client_id": "ACME-MFG", "limit": "lots"},
    "check_dangerous_goods": {"dg_class": "3", "allowed_modes": "SEA"},
}


def inject(gateway, monkeypatch, tool: str, times: int | None):
    """Return a malformed payload for `tool` the first `times` calls (None = always)."""
    real, state = gateway.call, {"left": times}

    async def call(name, args):
        if name == tool and (state["left"] is None or state["left"] > 0):
            if state["left"] is not None:
                state["left"] -= 1
            gateway.calls.append(name)
            return MALFORMED[tool]
        return await real(name, args)

    monkeypatch.setattr(gateway, "call", call)
    return state


def node_events(out):
    return [(e["node"], e["event"]) for e in out["audit_log"]]


# --------------------------------------------------------------------------- the router itself

def test_route_after_audit_maps_status_to_named_paths():
    assert route_after_audit({"status": "AUDITED"}) == "dispatch_approved"
    assert route_after_audit({"status": "SCHEMA_FAULT"}) == "trigger_mcp_schema_retry"
    assert route_after_audit({"status": "PENDING_REVIEW"}) == "interrupt_for_human_override"
    assert route_after_audit({"status": "SOMETHING_UNEXPECTED"}) == "interrupt_for_human_override"  # fail closed


def test_graph_wires_the_three_paths():
    edges = {(e.source, e.target, e.data) for e in build_graph().get_graph().edges}
    assert ("financial_auditor", "booking", "dispatch_approved") in edges
    assert ("financial_auditor", "mcp_schema_retry", "trigger_mcp_schema_retry") in edges
    assert ("financial_auditor", "human_review", "interrupt_for_human_override") in edges


# --------------------------------------------------------------------------- trigger_mcp_schema_retry

async def test_transient_schema_fault_is_retried_then_dispatched(orchestrator_factory, monkeypatch):
    async with orchestrator_factory() as orch:
        inject(orch.context.mcp, monkeypatch, "find_routes", times=1)
        out = await orch.submit(request_text(), "schema-once")

        assert out["status"] == Status.BOOKED
        assert out["schema_retries"] == {"find_routes": 1}
        calls = Counter(orch.context.mcp.calls)
        assert calls["find_routes"] == 2 and calls["calculate_duties"] == 2   # barrier: BOTH branches re-run
        ev = node_events(out)
        assert ev.index(("financial_auditor", "schema_fault")) < ev.index(("mcp_schema_retry", "retrying")) \
            < ev.index(("financial_auditor", "audit_passed"))
        assert out["audit_passes"] == 2
        [err] = out["errors"]
        assert (err["kind"], err["tool"], err["node"]) == ("SCHEMA", "find_routes", "logistics_agent")
        assert out["error_count"] == 1
        assert out["route_fault"] is None                                       # cleared on success


async def test_credit_payload_fault_reruns_only_the_auditor(orchestrator_factory, monkeypatch):
    async with orchestrator_factory() as orch:
        inject(orch.context.mcp, monkeypatch, "get_credit_position", times=1)
        out = await orch.submit(request_text(), "credit-fault")

        assert out["status"] == Status.BOOKED
        calls = Counter(orch.context.mcp.calls)
        assert calls["get_credit_position"] == 2 and calls["find_routes"] == 1
        assert out["schema_retries"] == {"get_credit_position": 1}


async def test_dg_payload_fault_names_the_right_tool(orchestrator_factory, monkeypatch):
    async with orchestrator_factory() as orch:
        inject(orch.context.mcp, monkeypatch, "check_dangerous_goods", times=1)
        out = await orch.submit(request_text(), "dg-fault")
        assert out["status"] == Status.BOOKED
        assert out["schema_retries"] == {"check_dangerous_goods": 1}


# --------------------------------------------------------------------------- interrupt_for_human_override

async def test_exhausted_retries_escalate_and_human_can_grant_fresh_budget(orchestrator_factory, monkeypatch):
    async with orchestrator_factory() as orch:
        fault = inject(orch.context.mcp, monkeypatch, "find_routes", times=None)
        out = await orch.submit(request_text(), "schema-always")

        payload = interrupt_payload(out)
        assert payload["stage"] == "schema"
        assert codes(out) == {"MCP_SCHEMA_INVALID"}
        assert payload["allowed_actions"] == ["amend", "reject"]                # cannot approve bad data
        assert orch.context.mcp.calls.count("find_routes") == 1 + orch.context.max_schema_retries
        assert out["schema_retries"] == {"find_routes": 2}
        assert "create_booking" not in orch.context.mcp.calls

        fault["left"] = 0                                                       # provider fixed its API
        out = await orch.resume("schema-always", {"action": "amend", "reviewer": "ops.lee",
                                                  "justification": "Carrier API patched"})
        assert out["status"] == Status.BOOKED
        assert out["schema_retries"] == {"find_routes": 1}                      # RESET then +1


async def test_vanished_tool_escalates_without_retrying(orchestrator_factory, monkeypatch):
    async with orchestrator_factory() as orch:
        gw = orch.context.mcp
        inject(gw, monkeypatch, "find_routes", times=None)
        real_list = gw.list_tools

        async def list_without_routes():
            return [t for t in await real_list() if t != "find_routes"]

        monkeypatch.setattr(gw, "list_tools", list_without_routes)
        out = await orch.submit(request_text(), "tool-gone")
        assert codes(out) == {"MCP_TOOL_UNAVAILABLE"}
        assert gw.calls.count("find_routes") == 1


# --------------------------------------------------------------------------- loop counters

async def test_review_rounds_are_bounded(orchestrator_factory):
    async with orchestrator_factory(max_review_rounds=3) as orch:
        out = await orch.submit(request_text(budget="$6,000"), "loop")
        for i in range(1, 3):
            out = await orch.resume("loop", {"action": "approve"})              # invalid: no reviewer
            assert interrupt_payload(out)["review_round"] == i + 1
        out = await orch.resume("loop", {"action": "approve"})
        assert out["status"] == Status.REJECTED
        assert "REVIEW_LOOP_LIMIT" in codes(out)
        assert out["review_rounds"] == 3


async def test_recursion_limit_is_applied(orchestrator_factory):
    async with orchestrator_factory(recursion_limit=25) as orch:
        assert orch._config("t")["recursion_limit"] == 25
        out = await orch.submit(request_text(), "recursion")
        assert out["status"] == Status.BOOKED


async def test_valid_override_still_works_alongside_counters(orchestrator_factory):
    async with orchestrator_factory() as orch:
        await orch.submit(request_text(budget="$6,000"), "approve")
        out = await orch.resume("approve", approve())
        assert out["status"] == Status.BOOKED and out["review_rounds"] == 1
