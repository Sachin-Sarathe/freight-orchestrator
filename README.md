# Cross-Border Freight Orchestrator

An autonomous multi-agent system, built with **LangGraph** and the **Model Context Protocol (MCP)**, that turns unstructured corporate freight requests into screened, routed, customs-assessed, financially audited bookings. A human steps in whenever a business or legal constraint is breached.

> *"Ship 2 t of UN1993 flammable liquid from Acme Manufacturing GmbH in Hamburg to Gulf Coast Chemicals Inc in Houston by Jan 20. Declared value $50k. Max $6k. Client ACME-MFG"*
> → sanctions clear → sea lane chosen → duty and DG surcharge computed → **$7,150 vs $6,000 budget** → paused for human review → approved → booked (idempotently).

> **Technical draft:** [`docs/TECHNICAL_DRAFT.md`](docs/TECHNICAL_DRAFT.md) covers the full AgentState schema (reducers, loop counters, error history), the routing after Node 4 (`dispatch_approved` / `trigger_mcp_schema_retry` / `interrupt_for_human_override`), and the state-memory lifecycle that keeps raw MCP payloads out of state.

---

## 1. Design principle: the LLM proposes, code decides

Real money and real legal exposure rule out letting a language model make a go/no-go decision. So the system draws a hard line:

| Concern | Who does it | Where |
|---|---|---|
| Understanding free text | LLM (OpenAI structured output), with a regex fallback | `llm.py` |
| Validating that understanding | Deterministic Pydantic + rules | `guardrails.validate_request` |
| Sanctions, routes, duties, DG rules, credit | External systems behind **MCP tools** | `mcp_server/server.py` |
| Every pass/fail decision | **Pure functions** (no I/O, no LLM, injected clock) | `guardrails.py` |
| Control flow, pausing, persistence | LangGraph state machine + checkpointer | `graph.py` |
| Overriding a soft rule | A named human, with a justification | `nodes/human_review.py` |

The LLM sees one schema: `ExtractedRequest`, in which every field is optional. It can't emit "approved", a route, or a price. If it leaves out a fact or makes one up, deterministic validation catches it and sends the request to a human instead of letting a guess through.

## 2. Topology

```mermaid
flowchart TD
    S((START)) --> R[1 · Input Router & Segmenter]
    R -- invalid / missing fields --> H
    R -- ok --> SA[2 · Global Sanctions Agent<br/>MCP: screen_entities]
    SA -- confirmed hit --> X((END · REJECTED))
    SA -- potential match / outage --> H
    SA -- clear --> L & C
    subgraph fan-out [parallel superstep]
      L[3A · Logistics Booking Agent<br/>MCP: find_routes]
      C[3B · Compliance & Customs Agent<br/>MCP: calculate_duties, check_dangerous_goods]
    end
    L --> F
    C --> F
    F[4 · Financial Auditor & Synthesizer<br/>fan-in barrier · MCP: get_credit_position]
    F -- all guardrails pass --> B[Booking<br/>MCP: create_booking · idempotent]
    F -- violations --> H{{5 · Human-in-the-Loop<br/>interrupt + checkpoint}}
    H -- approve --> B
    H -- amend budget --> F
    H -- amend deadline --> L & C
    H -- amend intake fields --> R
    H -- reject --> X2((END · REJECTED))
    B --> E((END · BOOKED))
```

How each requirement maps to the LangGraph implementation:

| Requirement | Implementation |
|---|---|
| Sequential start (1 → 2) | `add_edge(START, "router")`, then a conditional edge into `sanctions_agent` |
| Sanctions screening before any logistics work | 3A and 3B are reachable only from the sanctions node's `clear` branch (or a compliance officer's approval). The tests assert that the call log starts with `screen_entities` and that a confirmed hit makes no other call. |
| Parallel fan-out (3A ‖ 3B) | The conditional edge returns `["logistics_agent", "compliance_agent"]`, so both run in the same superstep. |
| Fan-in barrier (4) | `add_edge(["logistics_agent", "compliance_agent"], "financial_auditor")`. This is a *waiting* edge: the auditor is scheduled only after **both** branches finish. |
| HITL (5) on a conditional edge | `route_after_audit` sends the run to `human_review`, which calls `interrupt()`. The graph then pauses with its state persisted to SQLite. |

## 3. State and concurrency contract (`state.py`)

The two parallel branches write to the same state object in one superstep. To keep that safe:

- **3A writes only** `routes` and `selected_route`. **3B writes only** `customs`.
- Both may append to `audit_log` and `errors`, which use `operator.add` reducers.
- Neither writes `status`. LangGraph raises `InvalidUpdateError` if two nodes write the same key without a reducer in one step, so the framework enforces this rule; it isn't just a convention.
- **State holds plain JSON only** (`model_dump(mode="json")`, Decimals as strings, enum `.value`s). Any checkpointer can persist it, it's readable in an audit, and it needs no custom deserialisers. A test asserts this recursively.

## 4. Reconciliation at the fan-in

3A picks a lane **without knowing** 3B's dangerous-goods rules, because they run in parallel. Node 4 reconciles the two results:

1. If the chosen lane's mode is prohibited for the DG class (for example, Class 1 explosives by **air**), the auditor deterministically substitutes the cheapest compliant lane from 3A's evaluated candidates.
2. If no compliant lane exists, it raises `DG_MODE_CONFLICT`, which is **blocking**.

This happens in practice: carrier acceptance data said the air lane would take Class 1, but the regulation says no. The test `test_dg_mode_conflict_cannot_be_approved_only_amended` covers it.

The auditor then computes the landed cost in `Decimal`: **freight + DG surcharge + duty + import tax (VAT on the duty-paid value)**. It pulls the live credit position over MCP and runs every guardrail.

## 5. Guardrails and the human's authority

Each violation is either *overridable* or *blocking*:

| Violation | Blocking? | Raised by |
|---|---|---|
| `MISSING_FIELD`, `INVALID_*`, `DEADLINE_IN_PAST`, `NOT_CROSS_BORDER` | intake stage (amend or reject only) | Router |
| `SANCTIONS_CONFIRMED` | **Hard stop. Never reaches a human.** | Sanctions |
| `SANCTIONS_POTENTIAL_MATCH` | overridable (compliance officer clears a false positive) | Sanctions |
| `SANCTIONS_SCREENING_UNAVAILABLE` | blocking (fail closed) | Sanctions |
| `NO_FEASIBLE_ROUTE`, `DG_MODE_CONFLICT`, `UN_CLASS_MISMATCH`, `UNKNOWN_UN_NUMBER` | blocking | Auditor / DG tool |
| `CREDIT_LIMIT_EXCEEDED`, `CREDIT_ACCOUNT_BLOCKED`, `CREDIT_LEDGER_UNAVAILABLE` | blocking | Auditor |
| `OVER_BUDGET`, `DEADLINE_MISSED`, `APPROVAL_REQUIRED` (> threshold) | overridable | Auditor |

A human **can approve only overridable violations**. For a blocking violation the choices are:
- **amend**: change the budget or deadline, correct intake fields, or re-audit after finance raises a credit limit.
- **reject**.

The human's input is also guarded:
- It's schema-validated (`HumanDecision`), and a named reviewer and a justification are mandatory.
- A disallowed or malformed decision is refused and logged, and the graph re-interrupts.
- Every decision goes onto the append-only `audit_log` and `human_decisions` lists.

## 6. HITL persistence and resume

- The checkpointer is `AsyncSqliteSaver` (`FREIGHT_CHECKPOINT_DB`), keyed by `thread_id`.
- `interrupt()` returns a review payload: stage, violations, allowed actions, costs, and the `HumanDecision` JSON schema. That's enough to render a review UI.
- Resume with `Command(resume={...})` **from any process**. `test_over_budget_pauses_persists_and_resumes_in_new_process` opens a brand-new graph, MCP session, and DB connection, then resumes. It asserts that the only new tool call is `create_booking`, which shows that nothing upstream re-executes.
- An amendment re-enters only as far back as needed:
  - A new budget triggers a **re-audit**.
  - A new deadline re-runs **3A and 3B**, then the barrier and the audit again.
  - An intake correction re-enters at the **router**. The cached LLM extraction is reused, so the request isn't billed twice.

## 7. MCP tool layer

`freight.mcp_server.server` is a real MCP server built on the official Python SDK 2.x (`MCPServer`, the successor of FastMCP). It exposes six typed tools:

| Tool | Used by | Notes |
|---|---|---|
| `screen_entities(parties, countries)` | Node 2 | Normalised fuzzy matching against consolidated mock lists, plus country embargoes. Thresholds come from `.env`. |
| `find_routes(origin, dest, weight_kg)` | 3A | Priced lanes with mode, transit time, and accepted DG classes |
| `calculate_duties(hs_code, dest, value)` | 3B | Ad-valorem duty by HS heading, plus import VAT/GST |
| `check_dangerous_goods(un, class, weight)` | 3B | Authoritative class (catches mis-declarations), allowed modes, surcharge, required documents |
| `get_credit_position(client_id)` | 4 | Corporate credit ledger |
| `create_booking(idempotency_key, …)` | Booking | SQLite-backed and idempotent: a repeated key returns the original booking |

- **Transport:** the CLI launches the server as a **stdio subprocess**. Tests connect to the same server object **in-process**, so the protocol path (JSON-RPC, schemas, errors) is identical. One test also exercises the real stdio subprocess.
- **Isolation:** MCP is the integration boundary. To use a real sanctions vendor or a TMS rate engine, replace the tool body; no agent changes.

## 8. Failure handling

| Failure | Behaviour |
|---|---|
| MCP timeout or transport error | `TransientToolError` → the node's `RetryPolicy` retries up to 3 times with exponential backoff and jitter. If it still fails, the exception surfaces. The last checkpoint is intact, so `ainvoke(None, thread)` resumes. |
| Tool payload violates its schema | Caught in the node as a `SchemaFault`. Node 4 routes to `trigger_mcp_schema_retry`, which is bounded per tool. When the retries run out, a blocking `MCP_SCHEMA_INVALID` goes to a human (see the technical draft). |
| Tool reports an error | `ToolError`, never retried. It becomes a blocking violation and the run fails closed to a human. For example, the sanctions service being down never means the shipment is cleared. |
| LLM down, timed out, or malformed | `FallbackExtractor` degrades to the deterministic parser and records which method was used. |
| Duplicate booking (retry, crash, replay) | The idempotency key is derived from `thread_id`. The server's `INSERT OR IGNORE` returns the original booking. |
| Booking reached illegitimately | The booking node re-checks that the audit passed or a human approved, without trusting the edge. |
| Same `thread_id` submitted twice | Refused |

## 9. Project layout

```
src/freight/
  config.py          pydantic-settings, reads .env
  models.py          domain models (Decimal money, Violation, HumanDecision, …)
  state.py           FreightState + reducers and the concurrency contract
  guardrails.py      every deterministic rule (pure functions)
  llm.py             OpenAI structured-output extractor + rule-based fallback
  mcp_client.py      MCPGateway: one MCP session per run, timeouts, error taxonomy
  context.py         run-scoped dependencies (LangGraph runtime context, not checkpointed)
  graph.py           topology
  runner.py          wiring: settings → MCP → extractor → SQLite checkpointer → graph
  cli.py             freight run | resume | show
  nodes/             router, sanctions, logistics (3A), compliance (3B), auditor (4), human_review (5), booking
  mcp_server/        MCP tool server + mock data (watchlists, lanes, tariffs, DG rules, credit ledger)
tests/               guardrail unit tests, end-to-end graph scenarios, extractor + real stdio MCP test
```

## 10. Running it

```bash
uv sync                       # creates .venv from uv.lock
cp .env.example .env          # add OPENAI_API_KEY to enable LLM extraction (optional)
uv run pytest -q              # 65 tests; fully offline, no API key needed

# Over budget → human approves (in a separate process)
uv run freight run "Ship 2 t of UN1993 flammable liquid, class 3, HS 381400 from Acme Manufacturing GmbH \
  in Hamburg to Gulf Coast Chemicals Inc in Houston by Jan 20. Declared value \$50k. Max \$6k. Client ACME-MFG" \
  --thread demo-1
uv run freight resume --thread demo-1 --action approve --reviewer cfo.jane --justification "Strategic customer"

# DG conflict → approval refused → amend the deadline → re-routed by sea and booked
uv run freight run "Ship 500 kg of inert cartridges (UN0012, class 1.4, HS 3604.90) from Acme Manufacturing GmbH \
  in Hamburg, Germany to Gulf Coast Chemicals Inc in Houston, USA by Dec 26. Declared value \$20,000. \
  Budget \$9,000. Client ACME-MFG." --thread demo-dg
uv run freight resume --thread demo-dg --action amend --deadline 2027-01-31 --reviewer ops.lee --justification "Sea accepted"

uv run freight show --thread demo-dg   # full persisted state + audit trail
uv run freight-mcp                     # run the MCP server standalone (stdio) for other MCP clients
```

Mock reference data for trying scenarios:
- **Clients:** `ACME-MFG` (healthy credit), `BETA-IND` (only $3.5k available), `GAMMA-CHEM` (on hold).
- **Denied parties:** "Volga Petrochemical Trading LLC", "Golden Crescent Shipping Co", and similar names.
- **Embargoed destinations:** IR, KP, SY, CU.
- **Lanes:** DE→US, CN→DE, IN→GB, US→MX.

## 11. Configuration (`.env`)

All keys and tunables live in `.env`. That file is gitignored; `.env.example` is the committed template. The settings cover:
- the OpenAI key and model
- MCP timeout
- sanctions confirm and potential score thresholds
- auto-approval threshold
- the checkpoint and bookings DB paths
- log level

## 12. Production next steps

- **Data sources:** use real providers behind the same MCP tools: a sanctions vendor (Dow Jones, Refinitiv) with list-version pinning; carrier and TMS rate APIs; a tariff engine; and live FX for non-USD requests.
- **Transport and security:** run the MCP server over Streamable HTTP with OAuth, so tools are authenticated and per-tenant. Credit reservation should be a ledger *hold* placed at audit time and committed at booking.
- **Persistence:** move to a Postgres checkpointer. Set `LANGGRAPH_STRICT_MSGPACK=true` in the deployment environment, as the tests already do, so loading a checkpoint can never import arbitrary types.
- **Observability:** LangSmith or OpenTelemetry tracing per thread, and SLA timers on paused reviews with escalation.
- **Review UI:** build it from the `interrupt` payload, which already carries the `HumanDecision` JSON schema. Use RBAC so only compliance officers clear sanctions matches and only finance overrides budgets.
- **LLM evaluation:** run an eval set of messy real requests that measures field-level extraction accuracy, LLM vs. fallback.
