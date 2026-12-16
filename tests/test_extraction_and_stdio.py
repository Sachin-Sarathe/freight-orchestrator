from datetime import date
from decimal import Decimal

from freight.llm import FallbackExtractor, RuleBasedExtractor
from freight.mcp_client import MCPGateway, stdio_params

TODAY = date(2026, 12, 16)


async def test_rule_based_extractor_parses_messy_request():
    text = ("Hi team - need 2.5 tonnes of lithium ion batteries (UN3480 class 9, HS code 8507.60) moved "
            "from Shanghai Power Cells in Shanghai to Rhein Auto AG in Hamburg, Germany before Feb 3rd. "
            "Cargo value of $120k, budget cap at $15k. Account ID: ACME-MFG")
    r = await RuleBasedExtractor().extract(text, TODAY)
    assert (r.origin_country, r.destination_country) == ("CN", "DE")
    assert (r.shipper_name, r.consignee_name) == ("Shanghai Power Cells", "Rhein Auto AG")
    assert r.weight_kg == Decimal("2500")
    assert (r.un_number, r.hazmat_class, r.hs_code) == ("UN3480", "9", "8507.60")
    assert (r.declared_value_usd, r.budget_usd) == (Decimal("120000"), Decimal("15000"))
    assert r.deadline == date(2027, 2, 3)          # "Feb 3rd" said in December -> next year
    assert r.client_id == "ACME-MFG"


async def test_missing_facts_stay_null_rather_than_guessed():
    r = await RuleBasedExtractor().extract("Send some pallets to Germany asap", TODAY)
    assert r.budget_usd is None and r.client_id is None and r.deadline is None


async def test_llm_failure_falls_back_to_deterministic_parser():
    class Broken:
        name = "openai"

        async def extract(self, text, today):
            raise TimeoutError("LLM down")

    ex = FallbackExtractor(Broken(), RuleBasedExtractor())
    r = await ex.extract("Ship 100 kg from Hamburg to Houston by 2027-01-10. Budget $900. Client ACME-MFG", TODAY)
    assert r.client_id == "ACME-MFG" and ex.last_used.startswith("rule_based (fallback")


async def test_real_stdio_mcp_server(tmp_path):
    """Spawns `python -m freight.mcp_server.server` and talks MCP over stdin/stdout."""
    async with MCPGateway(stdio_params(str(tmp_path / "b.db")), timeout_seconds=30) as gw:
        assert "screen_entities" in await gw.list_tools()
        res = await gw.call("screen_entities", {"parties": ["Golden Crescent Shipping Co"], "countries": ["US"]})
        assert res["outcome"] == "CONFIRMED_MATCH"
