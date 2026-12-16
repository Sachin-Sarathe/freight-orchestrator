"""Deterministic guardrails.

Pure functions only: no I/O, no LLM, no clock reads (``today`` is always passed in).
Every pass/fail decision in the graph is made here so that it is unit-testable and
auditable. The LLM can *propose* (extract fields); it can never *decide*.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from freight.models import (
    CreditPosition,
    CustomsAssessment,
    ExtractedRequest,
    Mode,
    RouteOption,
    ShipmentRequest,
    Violation,
    money,
)

ISO_COUNTRIES = frozenset(
    """AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS
    BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE EG
    EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR
    HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR
    LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA NC NE NF NG
    NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW SA SB SC SD SE
    SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA
    UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW""".split()
)

DG_CLASSES = frozenset(
    ["1", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "2.1", "2.2", "2.3", "3", "4.1", "4.2", "4.3",
     "5.1", "5.2", "6.1", "6.2", "7", "8", "9"]
)

REQUIRED_FIELDS = (
    "shipper_name", "consignee_name", "origin_country", "destination_country", "weight_kg",
    "hs_code", "declared_value_usd", "budget_usd", "deadline", "client_id",
)


def dg_primary_class(hazmat_class: str | None) -> str | None:
    """'1.4' -> '1', '3' -> '3'. Mode restrictions and carrier acceptance are keyed on the primary class."""
    return hazmat_class.split(".")[0] if hazmat_class else None


# --------------------------------------------------------------------------- Node 1: intake


def apply_overrides(extracted: ExtractedRequest, overrides: dict[str, str]) -> ExtractedRequest:
    """Human-supplied corrections win over extraction; re-validated through the same model."""
    if not overrides:
        return extracted
    unknown = set(overrides) - set(ExtractedRequest.model_fields)
    if unknown:
        raise ValueError(f"Unknown override fields: {sorted(unknown)}")
    return ExtractedRequest.model_validate({**extracted.model_dump(), **overrides})


def validate_request(
    extracted: ExtractedRequest, today: date
) -> tuple[ShipmentRequest | None, list[Violation]]:
    v: list[Violation] = []
    data: dict[str, Any] = extracted.model_dump()

    for name in REQUIRED_FIELDS:
        if data.get(name) in (None, ""):
            v.append(Violation(code="MISSING_FIELD", message=f"Required field '{name}' could not be determined."))

    for key in ("origin_country", "destination_country"):
        if data.get(key):
            data[key] = str(data[key]).strip().upper()
            if data[key] not in ISO_COUNTRIES:
                v.append(Violation(code="INVALID_COUNTRY", message=f"{key}={data[key]!r} is not an ISO 3166-1 code."))
    if data.get("origin_country") and data.get("origin_country") == data.get("destination_country"):
        v.append(Violation(code="NOT_CROSS_BORDER", message="Origin and destination country are identical."))

    if data.get("hs_code"):
        data["hs_code"] = re.sub(r"\D", "", str(data["hs_code"]))
        if not 6 <= len(data["hs_code"]) <= 10:
            v.append(Violation(code="INVALID_HS_CODE", message="HS code must have 6-10 digits."))

    un, cls = data.get("un_number"), data.get("hazmat_class")
    if un:
        un = data["un_number"] = re.sub(r"\s", "", str(un)).upper()
        if not un.startswith("UN"):
            un = data["un_number"] = f"UN{un}"
        if not re.fullmatch(r"UN\d{4}", un):
            v.append(Violation(code="INVALID_UN_NUMBER", message=f"{un!r} is not a valid UN number."))
    if bool(un) != bool(cls):
        v.append(Violation(
            code="INCOMPLETE_DG_DECLARATION",
            message="Dangerous goods need both a UN number and a hazard class.",
        ))
    if cls and str(cls) not in DG_CLASSES:
        v.append(Violation(code="INVALID_DG_CLASS", message=f"Hazard class {cls!r} is not a UN class."))

    for key in ("weight_kg", "declared_value_usd", "budget_usd"):
        if data.get(key) is not None and Decimal(data[key]) <= 0:
            v.append(Violation(code="NON_POSITIVE_AMOUNT", message=f"{key} must be greater than zero."))

    if data.get("deadline") and data["deadline"] <= today:
        v.append(Violation(code="DEADLINE_IN_PAST", message=f"Deadline {data['deadline']} is not in the future."))

    if v:
        return None, v
    try:
        return ShipmentRequest.model_validate(data), []
    except ValidationError as exc:  # belt and braces: the model's own constraints
        return None, [Violation(code="INVALID_REQUEST", message=str(exc))]


# --------------------------------------------------------------------------- Node 3A: route selection


def evaluate_routes(
    lanes: Iterable[RouteOption],
    request: ShipmentRequest,
    today: date,
    allowed_modes: Iterable[Mode] | None = None,
) -> list[RouteOption]:
    """Annotate every candidate lane with an ETA and, if infeasible, the reason. Never drops data."""
    dg_class = dg_primary_class(request.hazmat_class)
    allowed = set(allowed_modes) if allowed_modes is not None else None
    out: list[RouteOption] = []
    for lane in lanes:
        eta = today + timedelta(days=lane.transit_days)
        code = reason = None
        if dg_class and dg_class not in lane.dg_classes_accepted:
            code, reason = "DG_CLASS_NOT_ACCEPTED", f"carrier does not accept DG class {dg_class}"
        elif eta > request.deadline:
            code, reason = "MISSES_DEADLINE", f"ETA {eta} misses deadline {request.deadline}"
        elif allowed is not None and lane.mode not in allowed:
            code, reason = "MODE_PROHIBITED", f"mode {lane.mode} prohibited for this cargo"
        out.append(lane.model_copy(update={"eta": eta, "rejection_reason": reason, "rejection_code": code}))
    return out


def pick_cheapest(routes: Iterable[RouteOption]) -> RouteOption | None:
    feasible = [r for r in routes if r.rejection_code is None]
    return min(feasible, key=lambda r: (r.freight_cost_usd, r.transit_days, r.lane_id), default=None)


# --------------------------------------------------------------------------- Node 4: financial audit


def check_route_present(route: RouteOption | None) -> list[Violation]:
    if route is None:
        return [Violation(code="NO_FEASIBLE_ROUTE", blocking=True,
                          message="No lane satisfies the deadline, DG acceptance and mode restrictions.")]
    return []


def check_dg_mode_compatibility(route: RouteOption | None, customs: CustomsAssessment) -> list[Violation]:
    if route is None or not customs.dg_applicable:
        return []
    if route.mode not in customs.dg_allowed_modes:
        return [Violation(code="DG_MODE_CONFLICT", blocking=True,
                          message=f"Class {customs.dg_class} may not move by {route.mode}; "
                                  f"allowed: {', '.join(customs.dg_allowed_modes) or 'none'}.")]
    return []


def check_deadline(route: RouteOption | None, deadline: date) -> list[Violation]:
    if route is not None and route.eta is not None and route.eta > deadline:
        return [Violation(code="DEADLINE_MISSED", message=f"ETA {route.eta} is after deadline {deadline}.")]
    return []


def check_budget(total: Decimal, budget: Decimal) -> list[Violation]:
    if money(total) > money(budget):
        return [Violation(code="OVER_BUDGET",
                          message=f"Landed cost ${money(total):,} exceeds budget ${money(budget):,} "
                                  f"by ${money(total - budget):,}.")]
    return []


def check_credit(total: Decimal, credit: CreditPosition) -> list[Violation]:
    if credit.status != "ACTIVE":
        return [Violation(code="CREDIT_ACCOUNT_BLOCKED", blocking=True,
                          message=f"Account {credit.client_id} is {credit.status}.")]
    if money(total) > credit.available_usd:
        return [Violation(code="CREDIT_LIMIT_EXCEEDED", blocking=True,
                          message=f"Landed cost ${money(total):,} exceeds available credit "
                                  f"${credit.available_usd:,}. Finance must raise the limit, then re-audit.")]
    return []


def check_approval_threshold(total: Decimal, threshold: Decimal) -> list[Violation]:
    if money(total) > money(threshold):
        return [Violation(code="APPROVAL_REQUIRED",
                          message=f"Landed cost ${money(total):,} is above the ${money(threshold):,} "
                                  "auto-approval threshold.")]
    return []


def has_blocking(violations: Iterable[Violation]) -> bool:
    return any(v.blocking for v in violations)
