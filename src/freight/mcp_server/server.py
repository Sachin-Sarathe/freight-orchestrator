"""Freight MCP tool server (MCP Python SDK 2.x `MCPServer`, formerly FastMCP).

Exposes the external systems the agents depend on as MCP tools:

  screen_entities        - Node 2  (sanctions / embargo screening)
  find_routes            - Node 3A (freight lane discovery + pricing)
  calculate_duties       - Node 3B (duties and import taxes)
  check_dangerous_goods  - Node 3B (DG classification, mode restrictions, documents)
  get_credit_position    - Node 4  (corporate credit ledger)
  create_booking         - booking (idempotent commit)

Backed by JSON mock data in ./data. Swap each tool body for a real provider (e.g. a
sanctions vendor API, a TMS rate engine) without touching the agents: the MCP
contract (name + typed arguments + JSON result) is the integration boundary.

Run standalone over stdio:  uv run freight-mcp
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

DATA_DIR = Path(__file__).parent / "data"
_LEGAL_SUFFIXES = r"\b(llc|ltd|limited|inc|co|corp|corporation|gmbh|ag|sa|fze|plc|bv|pvt|company)\b"


def _load(data_dir: Path, name: str) -> dict[str, Any]:
    return json.loads((data_dir / name).read_text())


def _normalise(name: str) -> str:
    name = re.sub(r"[^\w\s]", " ", name.lower())
    name = re.sub(_LEGAL_SUFFIXES, " ", name)
    return " ".join(name.split())


def _similarity(a: str, b: str) -> float:
    na, nb = _normalise(a), _normalise(b)
    direct = difflib.SequenceMatcher(None, na, nb).ratio()
    token_sorted = difflib.SequenceMatcher(None, " ".join(sorted(na.split())), " ".join(sorted(nb.split()))).ratio()
    return round(max(direct, token_sorted), 3)


def _money(d: Decimal) -> str:
    return str(d.quantize(Decimal("0.01")))


def create_server(
    data_dir: Path | None = None,
    bookings_db: str | None = None,
    confirmed_score: float | None = None,
    potential_score: float | None = None,
) -> MCPServer:
    data_dir = data_dir or DATA_DIR
    bookings_db = bookings_db or os.getenv("FREIGHT_BOOKINGS_DB", "bookings.db")
    confirmed = confirmed_score or float(os.getenv("FREIGHT_SANCTIONS_CONFIRMED_SCORE", "0.92"))
    potential = potential_score or float(os.getenv("FREIGHT_SANCTIONS_POTENTIAL_SCORE", "0.80"))

    watchlists = _load(data_dir, "watchlists.json")
    lanes = _load(data_dir, "lanes.json")
    tariffs = _load(data_dir, "tariffs.json")
    dg = _load(data_dir, "dangerous_goods.json")
    ledger = _load(data_dir, "credit_ledger.json")

    with sqlite3.connect(bookings_db) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS bookings (idempotency_key TEXT PRIMARY KEY, booking_ref TEXT NOT NULL,"
            " lane_id TEXT NOT NULL, carrier TEXT NOT NULL, total_usd TEXT NOT NULL, client_id TEXT NOT NULL)"
        )

    server = MCPServer("freight-tools", instructions="Sanctions, routing, customs, DG, credit and booking tools.")

    # ------------------------------------------------------------------ Node 2
    @server.tool()
    def screen_entities(parties: list[str], countries: list[str]) -> dict:
        """Screen party names against consolidated watchlists and countries against embargoes.

        Returns outcome CLEAR | POTENTIAL_MATCH | CONFIRMED_MATCH with per-hit scores.
        """
        hits: list[dict[str, Any]] = []
        for party in parties:
            for entry in watchlists["entities"]:
                score = _similarity(party, entry["name"])
                if score >= potential:
                    hits.append({
                        "party": party, "matched_name": entry["name"], "list_name": entry["list"],
                        "score": score, "status": "CONFIRMED" if score >= confirmed else "POTENTIAL",
                    })
        for country in countries:
            if reason := watchlists["embargoed_countries"].get(country.upper()):
                hits.append({"party": f"country:{country.upper()}", "matched_name": country.upper(),
                             "list_name": reason, "score": 1.0, "status": "CONFIRMED"})
        statuses = {h["status"] for h in hits}
        outcome = ("CONFIRMED_MATCH" if "CONFIRMED" in statuses
                   else "POTENTIAL_MATCH" if statuses else "CLEAR")
        return {"outcome": outcome, "hits": hits, "screened_parties": parties + countries,
                "list_version": watchlists["list_version"]}

    # ------------------------------------------------------------------ Node 3A
    @server.tool()
    def find_routes(origin_country: str, destination_country: str, weight_kg: str) -> dict:
        """List priced transit lanes for an origin/destination country pair.

        Prices are freight-only (no DG surcharge, no duties). weight_kg is a decimal string.
        """
        weight = Decimal(weight_kg)
        out = []
        for lane in lanes.get(f"{origin_country.upper()}-{destination_country.upper()}", []):
            cost = max(Decimal(lane["rate_per_kg"]) * weight, Decimal(lane["min_charge"]))
            out.append({
                "lane_id": lane["lane_id"], "carrier": lane["carrier"], "mode": lane["mode"],
                "transit_days": lane["transit_days"], "freight_cost_usd": _money(cost),
                "dg_classes_accepted": lane["dg_classes_accepted"],
            })
        return {"routes": out}

    # ------------------------------------------------------------------ Node 3B
    @server.tool()
    def calculate_duties(hs_code: str, destination_country: str, declared_value_usd: str) -> dict:
        """Compute ad-valorem duty and import tax (VAT/GST) for goods entering destination_country."""
        dest = destination_country.upper()
        rates = tariffs["duty_rates"].get(dest, {"*": "0.05"})
        duty_rate = Decimal(rates.get(hs_code[:4], rates["*"]))
        tax_rate = Decimal(tariffs["import_tax_rates"].get(dest, tariffs["import_tax_rates"]["*"]))
        value = Decimal(declared_value_usd)
        duty = value * duty_rate
        tax = (value + duty) * tax_rate  # VAT is levied on the duty-paid value
        return {"hs_code": hs_code, "duty_rate": str(duty_rate), "duty_usd": _money(duty),
                "import_tax_rate": str(tax_rate), "import_tax_usd": _money(tax)}

    @server.tool()
    def check_dangerous_goods(un_number: str, declared_class: str, weight_kg: str) -> dict:
        """Classify a UN number, verify the declared class, and return allowed modes, surcharge and documents."""
        violations: list[dict[str, Any]] = []
        ref = dg["un_numbers"].get(un_number.upper())
        if ref is None:
            violations.append({"code": "UNKNOWN_UN_NUMBER", "blocking": True,
                               "message": f"{un_number} is not in the DG reference table."})
            cls = declared_class
        else:
            cls = ref["class"]
            if declared_class.split(".")[0] != cls.split(".")[0]:
                violations.append({"code": "UN_CLASS_MISMATCH", "blocking": True,
                                   "message": f"{un_number} ({ref['name']}) is class {cls}, "
                                              f"declared as {declared_class}."})
        rule = dg["class_rules"].get(cls.split(".")[0])
        if rule is None:
            violations.append({"code": "DG_CLASS_UNSUPPORTED", "blocking": True,
                               "message": f"Class {cls} requires specialist handling not offered."})
            rule = {"allowed_modes": [], "surcharge_per_kg": "0", "documents": []}
        surcharge = Decimal(rule["surcharge_per_kg"]) * Decimal(weight_kg)
        return {"un_number": un_number.upper(), "dg_class": cls, "proper_shipping_name": ref and ref["name"],
                "allowed_modes": rule["allowed_modes"], "surcharge_usd": _money(surcharge),
                "required_documents": rule["documents"], "violations": violations}

    # ------------------------------------------------------------------ Node 4
    @server.tool()
    def get_credit_position(client_id: str) -> dict:
        """Return the corporate account's credit status, limit and utilisation."""
        acct = ledger.get(client_id.upper())
        if acct is None:
            return {"client_id": client_id, "status": "UNKNOWN", "credit_limit_usd": "0", "utilised_usd": "0"}
        return {"client_id": client_id.upper(), **acct}

    # ------------------------------------------------------------------ Booking
    @server.tool()
    def create_booking(idempotency_key: str, client_id: str, lane_id: str, carrier: str, total_usd: str) -> dict:
        """Commit a booking. Idempotent: repeating a key returns the original booking with created=false."""
        ref = "BK-" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:10].upper()
        with sqlite3.connect(bookings_db) as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO bookings VALUES (?, ?, ?, ?, ?, ?)",
                (idempotency_key, ref, lane_id, carrier, total_usd, client_id),
            )
            created = cur.rowcount == 1
            row = conn.execute(
                "SELECT booking_ref, lane_id, carrier, total_usd FROM bookings WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        return {"booking_ref": row[0], "idempotency_key": idempotency_key, "lane_id": row[1],
                "carrier": row[2], "total_usd": row[3], "created": created}

    return server


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    create_server().run()  # stdio transport


if __name__ == "__main__":
    main()
