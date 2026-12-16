"""State memory lifecycle: reducers, payload offloading, projections, message window, LLM view."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from freight.context import FreightContext
from freight.memory import PayloadStore, llm_view, project_routes, prune_messages
from freight.models import CustomsAssessment, Mode, RouteOption, ShipmentRequest, Status
from freight.nodes.auditor import reconcile_route
from freight.state import RESET, make_bounded_errors, merge_counts

from .conftest import TODAY, assert_plain_json, request_text


def state_bytes(values: dict) -> int:
    return len(json.dumps({k: v for k, v in values.items() if k != "messages"}, default=str))


# --------------------------------------------------------------------------- reducers

def test_merge_counts_sums_parallel_deltas_and_resets():
    after_3a = merge_counts({"find_routes": 1}, {"find_routes": 1})
    after_3b = merge_counts(after_3a, {"calculate_duties": 1})
    assert after_3b == {"find_routes": 2, "calculate_duties": 1}
    assert merge_counts(after_3b, {RESET: 1, "find_routes": 1}) == {"find_routes": 1}
    assert merge_counts(None, None) == {}


def test_bounded_errors_is_a_ring_buffer():
    reducer = make_bounded_errors(3)
    buf: list = []
    for i in range(5):
        buf = reducer(buf, [{"n": i}])
    assert [e["n"] for e in buf] == [2, 3, 4]


def test_prune_messages_keeps_window_and_pins_original_request():
    existing = [HumanMessage("original", id="m0")] + [AIMessage(f"note {i}", id=f"m{i}") for i in range(1, 6)]
    update = prune_messages(existing, [AIMessage("new", id="m6")], keep=4)
    removed = [u.id for u in update if isinstance(u, RemoveMessage)]
    assert removed == ["m1", "m2", "m3"]                     # oldest notes go, m0 stays
    assert update[-1].id == "m6"


# --------------------------------------------------------------------------- payload store & projections

def test_payload_store_is_content_addressed(tmp_path):
    store = PayloadStore(str(tmp_path / "p.db"))
    a = store.put("t", {"x": 1, "y": [1, 2]})
    b = store.put("t", {"y": [1, 2], "x": 1})               # same content, different key order
    assert a == b and a["ref"].startswith("sha256:")
    assert store.get(a["ref"]) == {"x": 1, "y": [1, 2]}


def _lane(i: int, mode=Mode.SEA, cost="1000", code=None) -> RouteOption:
    return RouteOption(lane_id=f"L{i}", carrier="C", mode=mode, transit_days=5, freight_cost_usd=Decimal(cost),
                       dg_classes_accepted=["3"], rejection_code=code)


def test_project_routes_keeps_top_k_feasible_plus_histogram():
    lanes = [_lane(i, cost=str(1000 + i)) for i in range(10)] + [_lane(99, code="MISSES_DEADLINE")]
    kept, summary = project_routes(lanes, k=3)
    assert [r.lane_id for r in kept] == ["L0", "L1", "L2"]
    assert summary == {"candidates": 11, "feasible": 10, "kept": 3, "rejected": {"MISSES_DEADLINE": 1}}


def test_auditor_rehydrates_full_candidates_when_top_k_has_no_compliant_lane(tmp_path):
    store = PayloadStore(str(tmp_path / "p.db"))
    raw = {"routes": [
        {"lane_id": "AIR1", "carrier": "C", "mode": "AIR", "transit_days": 2, "freight_cost_usd": "500",
         "dg_classes_accepted": ["1"]},
        {"lane_id": "SEA1", "carrier": "C", "mode": "SEA", "transit_days": 20, "freight_cost_usd": "900",
         "dg_classes_accepted": ["1"]},
    ]}
    ref = store.put("find_routes", raw)["ref"]
    req = ShipmentRequest(shipper_name="A", consignee_name="B", origin_country="DE", destination_country="US",
                          weight_kg=Decimal(10), hs_code="360490", un_number="UN0012", hazmat_class="1.4",
                          declared_value_usd=Decimal(1), budget_usd=Decimal(9999), deadline=date(2027, 3, 1),
                          client_id="X")
    customs = CustomsAssessment(hs_code="360490", duty_rate=Decimal(0), duty_usd=Decimal(0),
                                import_tax_rate=Decimal(0), import_tax_usd=Decimal(0), dg_applicable=True,
                                dg_class="1.4", dg_allowed_modes=[Mode.SEA, Mode.ROAD])
    ctx = FreightContext(mcp=None, extractor=None, payloads=store, today=TODAY)  # type: ignore[arg-type]
    air = RouteOption.model_validate(raw["routes"][0])

    route, source = reconcile_route(air, [air], customs, req, ctx, store, ref)   # top-K (K=1) = AIR only
    assert (route.lane_id, source) == ("SEA1", "rehydrated")


# --------------------------------------------------------------------------- through the graph

async def test_state_holds_projections_not_raw_payloads(orchestrator_factory):
    async with orchestrator_factory() as orch:
        out = await orch.submit(request_text(budget="$6,000"), "mem")     # pauses before compaction
        assert len(out["routes"]) <= orch.context.routes_top_k
        assert out["routes_summary"]["candidates"] == 3
        refs = {r["tool"]: r for r in out["payload_refs"]}
        assert set(refs) == {"screen_entities", "find_routes", "calculate_duties", "check_dangerous_goods"}
        assert orch.context.payloads.get(out["routes_ref"])["routes"][0]["lane_id"] == "HAM-HOU-SEA-STD"
        assert "screened_parties" not in out["sanctions"]                 # projected away

        out = await orch.resume("mem", {"action": "approve", "reviewer": "a", "justification": "fine"})
        assert out["status"] == Status.BOOKED
        assert out["routes"] == [] and out["routes_ref"]                  # compacted at terminal state


async def test_state_size_is_independent_of_tool_payload_size(orchestrator_factory, monkeypatch):
    """Measured, not estimated: a 300-lane find_routes payload must not grow graph state."""
    sizes = {}
    for n_lanes in (3, 300):
        async with orchestrator_factory() as orch:
            gw, real = orch.context.mcp, orch.context.mcp.call

            async def call(name, args, _real=real, _n=n_lanes):
                out = await _real(name, args)
                if name == "find_routes" and _n > 3:
                    base = out["routes"][0]
                    out = {"routes": [base | {"lane_id": f"BULK-{i:04d}", "freight_cost_usd": str(5000 + i)}
                                      for i in range(_n)] + out["routes"]}
                return out

            monkeypatch.setattr(gw, "call", call)
            out = await orch.submit(request_text(), f"size-{n_lanes}")
            assert out["status"] == Status.BOOKED
            raw = sum(r["bytes"] for r in out["payload_refs"])
            sizes[n_lanes] = (raw, state_bytes(out))
            assert "BULK-0299" not in json.dumps(out, default=str)           # tail never enters state

    (raw_small, state_small), (raw_big, state_big) = sizes[3], sizes[300]
    print(f"\nraw MCP bytes {raw_small} -> {raw_big}; state bytes {state_small} -> {state_big}")
    assert raw_big > 40 * raw_small                                          # payload grew ~50x
    assert abs(state_big - state_small) < 100                                # state did not (measured: +8 bytes)


async def test_messages_are_windowed_and_survive_checkpoint_roundtrip(orchestrator_factory):
    async with orchestrator_factory(message_window=5) as first:
        await first.submit(request_text(budget="$6,000"), "msgs")
    async with orchestrator_factory(message_window=5) as second:                # new process
        snap = await second.snapshot("msgs")
        msgs = snap["values"]["messages"]
        assert len(msgs) <= 5 + 2                                              # window + parallel appends
        assert isinstance(msgs[0], HumanMessage) and msgs[0].name == "client"  # pinned original request
        assert_plain_json(snap["values"])
        out = await second.resume("msgs", {"action": "approve", "reviewer": "a", "justification": "ok!"})
        assert len(out["messages"]) <= 5 and out["messages"][-1].name == "booking"


async def test_llm_view_respects_budget(orchestrator_factory):
    async with orchestrator_factory() as orch:
        out = await orch.submit(request_text(budget="$6,000"), "view")
        full = llm_view(out, budget_chars=4000)
        tiny = llm_view(out, budget_chars=200)
        assert len(tiny) <= 200 < len(full)
        assert json.loads(tiny)["status"] == "PENDING_REVIEW"                 # highest priority kept
        assert "routes" not in json.loads(full) and "audit_log" not in json.loads(full)
        assert interrupt_payload_summary(out)


def interrupt_payload_summary(out) -> bool:
    return len(out["__interrupt__"][0].value["summary"]) <= 1500
