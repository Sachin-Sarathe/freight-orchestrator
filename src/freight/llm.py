"""Node 1 extractors: free text -> `ExtractedRequest`.

`OpenAIExtractor` uses structured output (JSON schema derived from the Pydantic model),
so the LLM can only fill typed fields; it cannot add routing decisions or approvals.
`RuleBasedExtractor` is a deterministic regex parser used when no API key is configured
and as the fallback if the LLM call fails. Either way the result goes through
`guardrails.validate_request` before the graph trusts it.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Protocol

from freight.config import Settings
from freight.models import ExtractedRequest

log = logging.getLogger(__name__)


class Extractor(Protocol):
    name: str

    async def extract(self, text: str, today: date) -> ExtractedRequest: ...


# --------------------------------------------------------------------------- rule-based

CITY_COUNTRY = {
    "hamburg": "DE", "frankfurt": "DE", "munich": "DE", "bremen": "DE",
    "houston": "US", "new york": "US", "los angeles": "US", "chicago": "US", "savannah": "US",
    "shanghai": "CN", "shenzhen": "CN", "ningbo": "CN",
    "mumbai": "IN", "nhava sheva": "IN", "chennai": "IN",
    "felixstowe": "GB", "london": "GB", "manchester": "GB",
    "rotterdam": "NL", "singapore": "SG", "dubai": "AE", "jebel ali": "AE",
    "monterrey": "MX", "mexico city": "MX",
    "tehran": "IR", "bandar abbas": "IR", "pyongyang": "KP", "damascus": "SY", "havana": "CU",
}
COUNTRY_NAMES = {
    "germany": "DE", "usa": "US", "united states": "US", "us": "US", "china": "CN", "india": "IN",
    "uk": "GB", "united kingdom": "GB", "netherlands": "NL", "singapore": "SG", "uae": "AE",
    "mexico": "MX", "iran": "IR", "north korea": "KP", "syria": "SY", "cuba": "CU",
}
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _amount(raw: str | None) -> Decimal | None:
    if not raw:
        return None
    raw = raw.replace(",", "").strip().lower()
    mult = Decimal(1)
    if raw.endswith("k"):
        mult, raw = Decimal(1000), raw[:-1]
    elif raw.endswith("m"):
        mult, raw = Decimal(1_000_000), raw[:-1]
    try:
        return Decimal(raw) * mult
    except InvalidOperation:
        return None


def _resolve_place(place: str) -> tuple[str | None, str | None]:
    """'Hamburg, Germany' -> ('Hamburg', 'DE'); 'Houston' -> ('Houston', 'US')."""
    parts = [p.strip() for p in place.split(",") if p.strip()]
    city = parts[0] if parts else None
    country = None
    for p in reversed(parts):
        key = p.lower()
        if key in COUNTRY_NAMES:
            country = COUNTRY_NAMES[key]
            break
        if re.fullmatch(r"[A-Z]{2}", p):
            country = p
            break
    if country is None and city and city.lower() in CITY_COUNTRY:
        country = CITY_COUNTRY[city.lower()]
    if city and city.lower() in COUNTRY_NAMES:  # "from Germany to ..."
        city = None
    return city, country


def _date(text: str, today: date) -> date | None:
    if m := re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text):
        return date.fromisoformat(m.group(1))
    m = re.search(r"\b(?:by|before|no later than|deadline:?)\s+([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                  r"(?:,?\s+(\d{4}))?", text, re.I)
    if m and m.group(1).lower() in MONTHS:
        month, day = MONTHS[m.group(1).lower()], int(m.group(2))
        year = int(m.group(3)) if m.group(3) else today.year
        d = date(year, month, day)
        if not m.group(3) and d <= today:  # "by Jan 20" said in December means next year
            d = date(year + 1, month, day)
        return d
    return None


class RuleBasedExtractor:
    name = "rule_based"

    async def extract(self, text: str, today: date) -> ExtractedRequest:
        t = " ".join(text.split())
        out: dict = {}

        if m := re.search(r"([\d,]+(?:\.\d+)?)\s*(kg|kgs|kilograms?|t|tonnes?|tons?|mt|lbs?|pounds?)\b", t, re.I):
            qty, unit = Decimal(m.group(1).replace(",", "")), m.group(2).lower()
            factor = {"t": 1000, "tonne": 1000, "tonnes": 1000, "ton": 1000, "tons": 1000, "mt": 1000,
                      "lb": Decimal("0.45359237"), "lbs": Decimal("0.45359237"),
                      "pound": Decimal("0.45359237"), "pounds": Decimal("0.45359237")}.get(unit, 1)
            out["weight_kg"] = (qty * Decimal(factor)).quantize(Decimal("0.001"))

        if m := re.search(r"\bUN\s?-?(\d{4})\b", t, re.I):
            out["un_number"] = f"UN{m.group(1)}"
        if m := re.search(r"\b(?:hazard\s+)?class\s+(\d(?:\.\d)?)\b", t, re.I):
            out["hazmat_class"] = m.group(1)
        if m := re.search(r"\bHS(?:\s*code)?[:\s]+([\d.]{4,13})", t, re.I):
            out["hs_code"] = m.group(1).rstrip(".")

        money_re = r"\$?\s?([\d,]+(?:\.\d+)?\s?[kKmM]?)"
        if m := re.search(r"(?:declared|cargo|goods|customs|invoice)\s+value(?:\s+of)?[:\s]*(?:usd\s*)?" + money_re, t, re.I):
            out["declared_value_usd"] = _amount(m.group(1))
        if m := re.search(r"(?:budget(?:\s+(?:of|is|cap))?|max(?:imum)?|cap(?:ped)?\s+at|not\s+exceed)[:\s]*(?:usd\s*)?"
                          + money_re, t, re.I):
            out["budget_usd"] = _amount(m.group(1))

        if m := re.search(r"\b(?i:client|account)(?:\s*(?i:id))?[:\s]+([A-Z][A-Z0-9-]{2,})", t):
            out["client_id"] = m.group(1)

        out["deadline"] = _date(t, today)

        # "from <Party> in <Place> to <Party> in <Place>" or "from <Place> to <Place>"
        stop = r"(?=\.\s|\.$|;|\s+(?:by|before|declared|budget|max|client|with|must|deadline)\b)"
        m = re.search(r"\bfrom\s+(?P<sp>.+?)\s+(?:in|at)\s+(?P<op>.+?)\s+to\s+(?P<cp>.+?)\s+(?:in|at)\s+(?P<dp>.+?)" + stop, t, re.I)
        if m:
            out["shipper_name"], out["consignee_name"] = m.group("sp").strip(), m.group("cp").strip()
            o, d = m.group("op"), m.group("dp")
        elif m := re.search(r"\bfrom\s+(?P<op>.+?)\s+to\s+(?P<dp>.+?)" + stop, t, re.I):
            o, d = m.group("op"), m.group("dp")
        else:
            o = d = None
        if o:
            out["origin_city"], out["origin_country"] = _resolve_place(o)
        if d:
            out["destination_city"], out["destination_country"] = _resolve_place(d)
        if not out.get("shipper_name") and (m := re.search(r"\bshipper[:\s]+([^.;]+)", t, re.I)):
            out["shipper_name"] = m.group(1).strip()
        if not out.get("consignee_name") and (m := re.search(r"\bconsignee[:\s]+([^.;]+)", t, re.I)):
            out["consignee_name"] = m.group(1).strip()

        if m := re.search(r"\b(?:of|ship(?:ping)?)\s+[\d,.]+\s*\w+\s+(?:of\s+)?(.+?)(?=\s*\(|\s+from\b)", t, re.I):
            out["commodity"] = m.group(1).strip()

        return ExtractedRequest.model_validate({k: v for k, v in out.items() if v is not None})


# --------------------------------------------------------------------------- OpenAI

SYSTEM_PROMPT = """You extract structured freight-booking fields from a corporate client's request.
Rules:
- Copy facts only. If a field is not stated or cannot be derived unambiguously, return null. Never guess.
- Countries: ISO 3166-1 alpha-2 codes. Infer the country from a well-known city only if unambiguous.
- weight_kg: convert tonnes/lbs to kilograms.
- Money in USD as plain numbers (expand "18k" to 18000). Do not convert other currencies; return null.
- deadline: ISO date. Today is {today}; a date without a year means its next occurrence.
- un_number formatted UNxxxx; hazmat_class as written (e.g. "3", "1.4").
- You do NOT decide whether the shipment is allowed, affordable or compliant."""


class OpenAIExtractor:
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        from langchain_openai import ChatOpenAI

        assert settings.openai_api_key is not None
        llm = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
            timeout=settings.openai_timeout_seconds,
            max_retries=2,
        )
        self._chain = llm.with_structured_output(ExtractedRequest, method="json_schema")

    async def extract(self, text: str, today: date) -> ExtractedRequest:
        result = await self._chain.ainvoke([
            ("system", SYSTEM_PROMPT.format(today=today.isoformat())),
            ("human", text),
        ])
        return ExtractedRequest.model_validate(result)


class FallbackExtractor:
    """Primary (LLM) with a deterministic fallback; records which one produced the result."""

    def __init__(self, primary: Extractor, fallback: Extractor) -> None:
        self.primary, self.fallback = primary, fallback
        self.name = primary.name
        self.last_used = primary.name

    async def extract(self, text: str, today: date) -> ExtractedRequest:
        try:
            self.last_used = self.primary.name
            return await self.primary.extract(text, today)
        except Exception as exc:  # noqa: BLE001 - any LLM failure degrades to deterministic parsing
            log.warning("LLM extraction failed (%s); falling back to rule-based parser", exc)
            self.last_used = f"{self.fallback.name} (fallback after {type(exc).__name__})"
            return await self.fallback.extract(text, today)


def get_extractor(settings: Settings) -> Extractor:
    if settings.llm_available:
        return FallbackExtractor(OpenAIExtractor(settings), RuleBasedExtractor())
    return RuleBasedExtractor()
