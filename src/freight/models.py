"""Domain models.

All money is `Decimal` (serialised to strings in graph state / MCP payloads).
Graph state only ever holds JSON-able dicts (`model_dump(mode="json")`) so the
checkpointer can persist it without custom serialisers; nodes re-hydrate into
these models at their boundaries.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CENT = Decimal("0.01")


def money(value: Decimal | str | int | float) -> Decimal:
    """Quantise to cents (half-up). Floats are routed via str to avoid binary artefacts."""
    if isinstance(value, float):
        value = str(value)
    return Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


class Status(StrEnum):
    RECEIVED = "RECEIVED"
    PARSED = "PARSED"
    SCREENED = "SCREENED"
    AUDITED = "AUDITED"
    SCHEMA_FAULT = "SCHEMA_FAULT"  # an MCP payload failed validation; retry budget remains
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    BOOKED = "BOOKED"
    REJECTED = "REJECTED"


class Mode(StrEnum):
    SEA = "SEA"
    AIR = "AIR"
    ROAD = "ROAD"
    RAIL = "RAIL"


class ReviewStage(StrEnum):
    INTAKE = "intake"
    SANCTIONS = "sanctions"
    AUDIT = "audit"
    SCHEMA = "schema"  # MCP schema retries exhausted


# --------------------------------------------------------------------------- intake


class ExtractedRequest(BaseModel):
    """What the extractor (LLM or rule-based) is allowed to produce. Everything optional:
    missing data is surfaced by deterministic validation, never guessed."""

    shipper_name: str | None = Field(None, description="Legal name of the shipping (exporting) company")
    consignee_name: str | None = Field(None, description="Legal name of the receiving (importing) company")
    origin_city: str | None = None
    origin_country: str | None = Field(None, description="ISO 3166-1 alpha-2 code, e.g. DE")
    destination_city: str | None = None
    destination_country: str | None = Field(None, description="ISO 3166-1 alpha-2 code, e.g. US")
    weight_kg: Decimal | None = Field(None, description="Gross weight converted to kilograms")
    commodity: str | None = None
    hs_code: str | None = Field(None, description="Harmonized System code, digits only, e.g. 381400")
    un_number: str | None = Field(None, description="UN dangerous-goods number formatted UNxxxx, null if not hazardous")
    hazmat_class: str | None = Field(None, description="DG class, e.g. '3' or '2.1'; null if not hazardous")
    declared_value_usd: Decimal | None = Field(None, description="Customs value of goods in USD")
    budget_usd: Decimal | None = Field(None, description="Maximum all-in logistics spend (freight + duties) in USD")
    deadline: date | None = Field(None, description="Latest acceptable delivery date (ISO)")
    client_id: str | None = Field(None, description="Corporate account id, e.g. ACME-MFG")


class ShipmentRequest(BaseModel):
    """A fully validated request. Only constructed by `guardrails.validate_request`."""

    shipper_name: str
    consignee_name: str
    origin_city: str | None = None
    origin_country: str = Field(pattern=r"^[A-Z]{2}$")
    destination_city: str | None = None
    destination_country: str = Field(pattern=r"^[A-Z]{2}$")
    weight_kg: Decimal = Field(gt=0)
    commodity: str | None = None
    hs_code: str = Field(pattern=r"^\d{6,10}$")
    un_number: str | None = Field(None, pattern=r"^UN\d{4}$")
    hazmat_class: str | None = None
    declared_value_usd: Decimal = Field(gt=0)
    budget_usd: Decimal = Field(gt=0)
    deadline: date
    client_id: str
    currency: Literal["USD"] = "USD"

    @property
    def is_dangerous_goods(self) -> bool:
        return self.un_number is not None


# --------------------------------------------------------------------------- guardrail output


class Violation(BaseModel):
    code: str
    message: str
    blocking: bool = Field(
        False, description="Blocking violations cannot be approved by a human, only amended or rejected."
    )


# --------------------------------------------------------------------------- error history


class ErrorKind(StrEnum):
    TRANSIENT = "TRANSIENT"  # timeout / transport - retried by RetryPolicy
    TOOL = "TOOL"            # tool ran and reported an error - deterministic, not retried
    SCHEMA = "SCHEMA"        # tool payload failed schema validation - graph-level retry
    GUARD = "GUARD"          # an internal invariant refused to proceed


class ErrorRecord(BaseModel):
    ts: str
    node: str
    kind: ErrorKind
    tool: str | None = None
    message: str = Field(max_length=300)
    attempt: int | None = None


class SchemaFault(BaseModel):
    """A single MCP payload that failed validation. Written to a per-node slot in state."""

    node: str
    tool: str
    error: str


# --------------------------------------------------------------------------- domain results


class SanctionsHit(BaseModel):
    party: str
    matched_name: str
    list_name: str
    score: float
    status: Literal["CONFIRMED", "POTENTIAL"]


class SanctionsResult(BaseModel):
    outcome: Literal["CLEAR", "POTENTIAL_MATCH", "CONFIRMED_MATCH"]
    hits: list[SanctionsHit] = []
    screened_parties: list[str] = []
    list_version: str = ""


class RouteOption(BaseModel):
    lane_id: str
    carrier: str
    mode: Mode
    transit_days: int
    freight_cost_usd: Decimal
    dg_classes_accepted: list[str] = []
    eta: date | None = None
    rejection_reason: str | None = None
    rejection_code: Literal["DG_CLASS_NOT_ACCEPTED", "MISSES_DEADLINE", "MODE_PROHIBITED"] | None = None

    @field_validator("freight_cost_usd")
    @classmethod
    def _q(cls, v: Decimal) -> Decimal:
        return money(v)


class RoutesPayload(BaseModel):
    """Envelope of the `find_routes` MCP tool. Validating the whole envelope means any
    malformed shape (missing key, wrong type, bad lane) surfaces as one ValidationError."""

    routes: list[RouteOption]


class DutiesPayload(BaseModel):
    """Envelope of the `calculate_duties` MCP tool."""

    hs_code: str
    duty_rate: Decimal
    duty_usd: Decimal
    import_tax_rate: Decimal
    import_tax_usd: Decimal


class DangerousGoodsPayload(BaseModel):
    """Envelope of the `check_dangerous_goods` MCP tool."""

    dg_class: str
    allowed_modes: list[Mode]
    surcharge_usd: Decimal
    required_documents: list[str]
    violations: list[Violation]


class CustomsAssessment(BaseModel):
    hs_code: str
    duty_rate: Decimal
    duty_usd: Decimal
    import_tax_rate: Decimal
    import_tax_usd: Decimal
    # Dangerous goods
    dg_applicable: bool = False
    dg_class: str | None = None
    dg_allowed_modes: list[Mode] = []
    dg_surcharge_usd: Decimal = Decimal("0")
    required_documents: list[str] = []
    dg_violations: list[Violation] = []


class CostBreakdown(BaseModel):
    freight_usd: Decimal
    dg_surcharge_usd: Decimal
    duty_usd: Decimal
    import_tax_usd: Decimal

    @property
    def total_usd(self) -> Decimal:
        return money(self.freight_usd + self.dg_surcharge_usd + self.duty_usd + self.import_tax_usd)


class CreditPosition(BaseModel):
    client_id: str
    status: Literal["ACTIVE", "ON_HOLD", "UNKNOWN"]
    credit_limit_usd: Decimal
    utilised_usd: Decimal

    @property
    def available_usd(self) -> Decimal:
        return money(self.credit_limit_usd - self.utilised_usd)


class AuditResult(BaseModel):
    costs: CostBreakdown
    total_usd: Decimal
    budget_usd: Decimal
    credit_available_usd: Decimal
    selected_route: RouteOption | None
    route_substituted: bool = False
    violations: list[Violation] = []

    @property
    def passed(self) -> bool:
        return not self.violations


class HumanDecision(BaseModel):
    action: Literal["approve", "reject", "amend"]
    reviewer: str = Field(min_length=1)
    justification: str = Field(min_length=3)
    new_budget_usd: Decimal | None = Field(None, gt=0)
    new_deadline: date | None = None
    field_overrides: dict[str, str] = Field(
        default_factory=dict, description="Intake-stage corrections, e.g. {'client_id': 'ACME-MFG'}"
    )


class Booking(BaseModel):
    booking_ref: str
    idempotency_key: str
    lane_id: str
    carrier: str
    total_usd: Decimal
    created: bool = Field(description="False when an earlier booking with the same key was returned")
