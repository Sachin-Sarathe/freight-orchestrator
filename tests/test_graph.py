"""End-to-end scenarios: real graph, real MCP server (in-process transport), SQLite checkpoints."""

from __future__ import annotations

from decimal import Decimal

import pytest

from freight.mcp_client import TransientToolError
from freight.models import Status
from freight.runner import Orchestrator

from .conftest import assert_plain_json, request_text


def nodes_in_order(out) -> list[str]:
    return [e["node"] for e in out["audit_log"]]


def codes(out) -> set[str]:
    return {v["code"] for v in out.get("violations") or []}


def interrupt_payload(out) -> dict:
    assert "__interrupt__" in out, f"expected a pause, got status {out.get('status')}"
    return out["__interrupt__"][0].value


def approve(**kw):
    return {"action": "approve", "reviewer": "j.doe", "justification": "Q4 priority order"} | kw


def amend(**kw):
    return {"action": "amend", "reviewer": "j.doe", "justification": "Client confirmed"} | kw


# ------------------------------------------------------------------ happy path + topology

async def test_happy_path_books_and_fan_in_waits_for_both_branches(orchestrator_factory):
    async with orchestrator_factory() as orch:
        out = await orch.submit(request_text(), "happy")

        assert out["status"] == Status.BOOKED
        assert_plain_json(out)
        assert out["booking"]["created"] is True
        assert out["audit"]["total_usd"] == "7150.00"  # 3200 freight + 700 DG + 3250 duty + 0 tax
        assert out["selected_route"]["lane_id"] == "HAM-HOU-SEA-STD"

        order = nodes_in_order(out)
        assert order[:2] == ["router", "sanctions_agent"]
        auditor = order.index("financial_auditor")
        last_3a = max(i for i, n in enumerate(order) if n == "logistics_agent")
        last_3b = max(i for i, n in enumerate(order) if n == "compliance_agent")
        assert auditor > last_3a and auditor > last_3b, "fan-in barrier must wait for 3A and 3B"
        assert order[-1] == "booking"

        calls = orch.context.mcp.calls
        assert calls[0] == "screen_entities"                       # sanctions before any logistics
        assert calls.index("get_credit_position") > max(calls.index("find_routes"), calls.index("calculate_duties"))


async def test_mcp_server_exposes_all_tools(orchestrator_factory):
    async with orchestrator_factory() as orch:
        assert set(await orch.context.mcp.list_tools()) == {
            "screen_entities", "find_routes", "calculate_duties", "check_dangerous_goods",
            "get_credit_position", "create_booking"}


# ------------------------------------------------------------------ sanctions

@pytest.mark.parametrize("consignee,dest", [
    ("Volga Petrochemicals Trading", "Houston, USA"),        # denied party (fuzzy, above confirm threshold)
    ("Gulf Coast Chemicals Inc", "Tehran, Iran"),            # embargoed destination
])
async def test_confirmed_sanctions_hit_is_hard_stop(orchestrator_factory, consignee, dest):
    async with orchestrator_factory() as orch:
        out = await orch.submit(request_text(consignee=consignee, dest=dest), "sanctioned")

        assert out["status"] == Status.REJECTED
        assert "__interrupt__" not in out                        # no human override path
        assert codes(out) == {"SANCTIONS_CONFIRMED"}
        assert orch.context.mcp.calls == ["screen_entities"]     # no routing / customs / credit calls
        assert "logistics_agent" not in nodes_in_order(out)


async def test_potential_match_goes_to_compliance_officer_then_continues(orchestrator_factory):
    async with orchestrator_factory() as orch:
        out = await orch.submit(request_text(consignee="Meridian Components Ltd", dest="Houston, USA"), "potential")
        payload = interrupt_payload(out)
        assert payload["stage"] == "sanctions" and "approve" in payload["allowed_actions"]
        assert "find_routes" not in orch.context.mcp.calls

        out = await orch.resume("potential", approve(justification="Different legal entity; LEI verified"))
        assert out["status"] == Status.BOOKED
        assert out["human_decisions"][0]["stage"] == "sanctions"


# ------------------------------------------------------------------ HITL + persistence

async def test_over_budget_pauses_persists_and_resumes_in_new_process(orchestrator_factory):
    async with orchestrator_factory() as first:
        out = await first.submit(request_text(budget="$6,000"), "overbudget")
        payload = interrupt_payload(out)
        assert_plain_json({k: v for k, v in out.items() if k != "__interrupt__"})  # pre-serialisation values
        assert payload["stage"] == "audit"
        assert codes(out) == {"OVER_BUDGET"}
        assert payload["allowed_actions"] == ["approve", "amend", "reject"]
        assert "create_booking" not in first.context.mcp.calls

    # Simulated restart: brand-new MCP session, graph and checkpointer connection.
    async with orchestrator_factory() as second:
        snap = await second.snapshot("overbudget")
        assert snap["next"] == ["human_review"] and snap["interrupts"]
        assert_plain_json(snap["values"])

        out = await second.resume("overbudget", approve())
        assert out["status"] == Status.BOOKED
        assert_plain_json((await second.snapshot("overbudget"))["values"])
        assert second.context.mcp.calls == ["create_booking"]   # nothing upstream re-executed
        assert out["human_decisions"][-1]["action"] == "approve"


async def test_amended_budget_reaudits_without_rerouting(orchestrator_factory):
    async with orchestrator_factory() as orch:
        await orch.submit(request_text(budget="$6,000"), "amend-budget")
        out = await orch.resume("amend-budget", amend(new_budget_usd="8000"))

        assert out["status"] == Status.BOOKED
        assert out["request"]["budget_usd"] == "8000"
        assert orch.context.mcp.calls.count("find_routes") == 1
        assert orch.context.mcp.calls.count("get_credit_position") == 2


async def test_reject_ends_without_booking(orchestrator_factory):
    async with orchestrator_factory() as orch:
        await orch.submit(request_text(budget="$6,000"), "reject")
        out = await orch.resume("reject", {"action": "reject", "reviewer": "j.doe", "justification": "Too costly"})
        assert out["status"] == Status.REJECTED and not out.get("booking")


async def test_invalid_human_input_is_refused_and_reprompted(orchestrator_factory):
    async with orchestrator_factory() as orch:
        await orch.submit(request_text(budget="$6,000"), "bad-input")
        out = await orch.resume("bad-input", {"action": "approve"})            # missing reviewer/justification
        assert interrupt_payload(out)["stage"] == "audit"
        assert nodes_in_order(out)[-1] == "human_review"
        assert out["audit_log"][-1]["event"] == "decision_refused"


# ------------------------------------------------------------------ deterministic blocks

async def test_dg_mode_conflict_cannot_be_approved_only_amended(orchestrator_factory):
    async with orchestrator_factory() as orch:
        text = ("Ship 500 kg of inert cartridges (UN0012, class 1.4, HS 3604.90) from Acme Manufacturing GmbH in "
                "Hamburg, Germany to Gulf Coast Chemicals Inc in Houston, USA by 2026-12-26. Declared value "
                "$20,000. Budget $9,000. Client ACME-MFG.")
        out = await orch.submit(text, "dg")
        payload = interrupt_payload(out)
        # Carrier data says the AIR lane takes class 1; DG rules (3B) forbid class 1 by air.
        assert out["selected_route"]["mode"] == "AIR"
        assert "DG_MODE_CONFLICT" in codes(out)
        assert "approve" not in payload["allowed_actions"]

        out = await orch.resume("dg", approve())                                    # refused
        assert out["audit_log"][-1]["event"] == "decision_refused"

        out = await orch.resume("dg", amend(new_deadline="2027-01-31"))             # re-runs 3A + 3B
        assert out["status"] == Status.BOOKED
        assert out["audit"]["selected_route"]["mode"] == "SEA"
        assert orch.context.mcp.calls.count("find_routes") == 2


@pytest.mark.parametrize("client,code", [("BETA-IND", "CREDIT_LIMIT_EXCEEDED"),
                                         ("GAMMA-CHEM", "CREDIT_ACCOUNT_BLOCKED")])
async def test_credit_ledger_blocks(orchestrator_factory, client, code):
    async with orchestrator_factory() as orch:
        out = await orch.submit(request_text(client=client), f"credit-{client}")
        assert code in codes(out)
        assert "approve" not in interrupt_payload(out)["allowed_actions"]


async def test_incomplete_request_goes_to_intake_review_and_can_be_corrected(orchestrator_factory):
    async with orchestrator_factory() as orch:
        text = request_text().replace(" Client ACME-MFG.", "")
        out = await orch.submit(text, "intake")
        payload = interrupt_payload(out)
        assert payload["stage"] == "intake" and payload["allowed_actions"] == ["amend", "reject"]
        assert orch.context.mcp.calls == []                       # nothing external before validation

        out = await orch.resume("intake", amend(field_overrides={"client_id": "ACME-MFG"}))
        assert out["status"] == Status.BOOKED
        assert out["request"]["client_id"] == "ACME-MFG"


# ------------------------------------------------------------------ resilience

async def test_transient_mcp_failure_is_retried(orchestrator_factory, monkeypatch):
    async with orchestrator_factory() as orch:
        gateway = orch.context.mcp
        real_call, failures = gateway.call, {"left": 1}

        async def flaky(tool, args):
            if tool == "find_routes" and failures["left"]:
                failures["left"] -= 1
                raise TransientToolError("simulated timeout")
            return await real_call(tool, args)

        monkeypatch.setattr(gateway, "call", flaky)
        out = await orch.submit(request_text(), "flaky")
        assert out["status"] == Status.BOOKED


async def test_booking_is_idempotent(orchestrator_factory):
    async with orchestrator_factory() as orch:
        args = {"idempotency_key": "k-1", "client_id": "ACME-MFG", "lane_id": "L", "carrier": "C", "total_usd": "1.00"}
        first = await orch.context.mcp.call("create_booking", args)
        second = await orch.context.mcp.call("create_booking", args | {"total_usd": "999.00"})
        assert first["created"] is True and second["created"] is False
        assert second["booking_ref"] == first["booking_ref"] and second["total_usd"] == "1.00"


async def test_duplicate_thread_is_refused(orchestrator_factory):
    async with orchestrator_factory() as orch:
        await orch.submit(request_text(), "dup")
        with pytest.raises(ValueError):
            await orch.submit(request_text(), "dup")
        assert Decimal(orch.context.approval_threshold_usd) == Decimal("100000")
