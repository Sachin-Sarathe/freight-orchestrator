"""Command line entry point.

  freight run "Ship 2t of UN1993 ... budget $12k ..." --thread T1
  freight resume --thread T1 --action approve --reviewer jdoe --justification "Q4 priority"
  freight resume --thread T1 --action amend --budget 9000 --reviewer jdoe --justification "Budget raised"
  freight show --thread T1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from typing import Any

from dotenv import load_dotenv

from freight.models import HumanDecision
from freight.runner import Orchestrator, open_orchestrator


def _print_outcome(thread_id: str, out: dict[str, Any]) -> None:
    print(f"\nthread:  {thread_id}")
    print(f"status:  {out.get('status')}")
    if audit := out.get("audit"):
        route = audit.get("selected_route") or {}
        print(f"route:   {route.get('lane_id')} ({route.get('mode')}, {route.get('carrier')}, ETA {route.get('eta')})")
        c = audit["costs"]
        print(f"cost:    freight {c['freight_usd']} + DG {c['dg_surcharge_usd']} + duty {c['duty_usd']} "
              f"+ tax {c['import_tax_usd']} = USD {audit['total_usd']} (budget {audit['budget_usd']})")
    if booking := out.get("booking"):
        print(f"booking: {booking['booking_ref']} ({'new' if booking['created'] else 'replayed'})")
    if (log := out.get("audit_log")) and log[-1]["event"] == "decision_refused":
        print(f"refused: {log[-1]['reason']}")
    for v in out.get("violations") or []:
        print(f"  ! {v['code']}{' [BLOCKING]' if v['blocking'] else ''}: {v['message']}")
    if interrupts := out.get("__interrupt__"):
        payload = interrupts[0].value
        print(f"\nPAUSED for human review (stage={payload['stage']}); allowed: {payload['allowed_actions']}")
        print(f"resume:  freight resume --thread {thread_id} --action <{'|'.join(payload['allowed_actions'])}> "
              "--reviewer <id> --justification <text> [--budget N] [--deadline YYYY-MM-DD] [--set field=value]")


async def _main(args: argparse.Namespace) -> int:
    async with open_orchestrator() as orch:
        try:
            return await _dispatch(orch, args)
        except ValueError as exc:  # caught inside the MCP task group so it isn't wrapped in an ExceptionGroup
            print(f"error: {exc}", file=sys.stderr)
            return 2


async def _dispatch(orch: Orchestrator, args: argparse.Namespace) -> int:
    if args.cmd == "run":
        thread = args.thread or f"req-{uuid.uuid4().hex[:8]}"
        _print_outcome(thread, await orch.submit(args.text, thread))
    elif args.cmd == "resume":
        decision = HumanDecision(
            action=args.action, reviewer=args.reviewer, justification=args.justification,
            new_budget_usd=args.budget, new_deadline=args.deadline,
            field_overrides=dict(kv.split("=", 1) for kv in args.set or []),
        )
        _print_outcome(args.thread, await orch.resume(args.thread, decision))
    elif args.cmd == "show":
        print(json.dumps(await orch.snapshot(args.thread), indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="freight", description="Cross-border freight orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="submit a natural-language freight request")
    run.add_argument("text")
    run.add_argument("--thread", help="thread id (default: generated)")

    res = sub.add_parser("resume", help="resume a paused thread with a human decision")
    res.add_argument("--thread", required=True)
    res.add_argument("--action", required=True, choices=["approve", "reject", "amend"])
    res.add_argument("--reviewer", required=True)
    res.add_argument("--justification", required=True)
    res.add_argument("--budget", help="new budget in USD (amend)")
    res.add_argument("--deadline", help="new deadline YYYY-MM-DD (amend)")
    res.add_argument("--set", action="append", metavar="FIELD=VALUE", help="intake correction (amend)")

    show = sub.add_parser("show", help="print persisted state, pending interrupts and audit trail")
    show.add_argument("--thread", required=True)

    args = p.parse_args(argv)
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
