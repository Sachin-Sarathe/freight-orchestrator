from datetime import date
from decimal import Decimal

import pytest

from freight import guardrails as g
from freight.models import CreditPosition, CustomsAssessment, ExtractedRequest, Mode, RouteOption, money

TODAY = date(2026, 12, 16)


def extracted(**over) -> ExtractedRequest:
    base = dict(
        shipper_name="Acme", consignee_name="Gulf", origin_country="DE", destination_country="US",
        weight_kg=Decimal("100"), hs_code="3814.00", declared_value_usd=Decimal("1000"),
        budget_usd=Decimal("5000"), deadline=date(2027, 1, 30), client_id="ACME-MFG",
    )
    return ExtractedRequest(**(base | over))


def route(mode=Mode.SEA, days=10, cost="1000", classes=("3",), lane="L1") -> RouteOption:
    return RouteOption(lane_id=lane, carrier="C", mode=mode, transit_days=days,
                       freight_cost_usd=Decimal(cost), dg_classes_accepted=list(classes))


# ---------------------------------------------------------------- validate_request

def test_valid_request_normalises_hs_code():
    req, v = g.validate_request(extracted(), TODAY)
    assert v == [] and req is not None
    assert req.hs_code == "381400"


@pytest.mark.parametrize("field", g.REQUIRED_FIELDS)
def test_each_required_field_is_enforced(field):
    _, v = g.validate_request(extracted(**{field: None}), TODAY)
    assert any(x.code == "MISSING_FIELD" and field in x.message for x in v)


@pytest.mark.parametrize("over,code", [
    ({"deadline": TODAY}, "DEADLINE_IN_PAST"),
    ({"destination_country": "DE"}, "NOT_CROSS_BORDER"),
    ({"origin_country": "XX"}, "INVALID_COUNTRY"),
    ({"budget_usd": Decimal("0")}, "NON_POSITIVE_AMOUNT"),
    ({"hs_code": "38"}, "INVALID_HS_CODE"),
    ({"un_number": "UN1993"}, "INCOMPLETE_DG_DECLARATION"),
    ({"un_number": "UN1993", "hazmat_class": "11"}, "INVALID_DG_CLASS"),
    ({"un_number": "UN19", "hazmat_class": "3"}, "INVALID_UN_NUMBER"),
])
def test_request_violations(over, code):
    req, v = g.validate_request(extracted(**over), TODAY)
    assert req is None and code in {x.code for x in v}


def test_overrides_are_revalidated_and_unknown_fields_rejected():
    fixed = g.apply_overrides(extracted(client_id=None), {"client_id": "ACME-MFG"})
    assert g.validate_request(fixed, TODAY)[1] == []
    with pytest.raises(ValueError):
        g.apply_overrides(extracted(), {"approved": "true"})


# ---------------------------------------------------------------- routes

def test_route_selection_filters_then_picks_cheapest():
    req, _ = g.validate_request(extracted(un_number="UN1993", hazmat_class="3", deadline=date(2026, 12, 30)), TODAY)
    lanes = [route(cost="500", days=30, lane="slow"),              # misses deadline
             route(cost="400", classes=("9",), lane="no-dg"),      # carrier refuses class 3
             route(cost="900", lane="ok-expensive"),
             route(cost="700", mode=Mode.AIR, days=2, lane="ok-cheap")]
    evaluated = g.evaluate_routes(lanes, req, TODAY)
    assert g.pick_cheapest(evaluated).lane_id == "ok-cheap"
    reasons = {r.lane_id: r.rejection_reason for r in evaluated}
    assert "deadline" in reasons["slow"] and "class 3" in reasons["no-dg"]
    # with a DG mode restriction the cheapest *compliant* lane wins
    restricted = g.evaluate_routes(lanes, req, TODAY, allowed_modes=[Mode.SEA])
    assert g.pick_cheapest(restricted).lane_id == "ok-expensive"


def test_no_feasible_route_is_blocking():
    [v] = g.check_route_present(None)
    assert v.code == "NO_FEASIBLE_ROUTE" and v.blocking


# ---------------------------------------------------------------- financial

def test_budget_boundary_and_rounding():
    assert g.check_budget(Decimal("5000.00"), Decimal("5000")) == []
    assert g.check_budget(Decimal("5000.004"), Decimal("5000")) == []   # rounds to 5000.00
    assert g.check_budget(Decimal("5000.005"), Decimal("5000"))[0].code == "OVER_BUDGET"
    assert money(0.1 + 0.2) == Decimal("0.30")                           # floats routed via str


def test_credit_checks():
    active = CreditPosition(client_id="A", status="ACTIVE", credit_limit_usd=Decimal("1000"), utilised_usd=Decimal("400"))
    assert g.check_credit(Decimal("600"), active) == []
    [over] = g.check_credit(Decimal("600.01"), active)
    assert over.code == "CREDIT_LIMIT_EXCEEDED" and over.blocking
    hold = active.model_copy(update={"status": "ON_HOLD"})
    assert g.check_credit(Decimal("1"), hold)[0].code == "CREDIT_ACCOUNT_BLOCKED"


def test_dg_mode_conflict_and_threshold():
    customs = CustomsAssessment(hs_code="360400", duty_rate=Decimal(0), duty_usd=Decimal(0),
                                import_tax_rate=Decimal(0), import_tax_usd=Decimal(0),
                                dg_applicable=True, dg_class="1.4", dg_allowed_modes=[Mode.SEA, Mode.ROAD])
    assert g.check_dg_mode_compatibility(route(mode=Mode.SEA), customs) == []
    [v] = g.check_dg_mode_compatibility(route(mode=Mode.AIR), customs)
    assert v.code == "DG_MODE_CONFLICT" and v.blocking
    assert g.check_approval_threshold(Decimal("100000"), Decimal("100000")) == []
    assert g.check_approval_threshold(Decimal("100000.01"), Decimal("100000"))[0].code == "APPROVAL_REQUIRED"
