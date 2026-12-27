"""Owner CLI for supervised handoffs (file-based; nothing is sent anywhere).

    python -m jarvis.agents.cli export --to codex --role code_review \
        --objective "Review src/jarvis/agents for contract bypasses" \
        --input src/jarvis/agents/envelope.py --test "pytest tests/security/test_handoff_adversarial.py -q"
    python -m jarvis.agents.cli ingest <handoff_id> <report.json> [--verify-container [--commit SHA]]
    python -m jarvis.agents.cli decide <handoff_id> accept|reject [--note TEXT]   # interactive confirmation
    python -m jarvis.agents.cli list
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

from jarvis.agents.context import ContextBuilder
from jarvis.agents.envelope import build_envelope
from jarvis.agents.export import export_handoff
from jarvis.agents.failover import FailoverPlanner, FailoverResult
from jarvis.agents.ledger import HandoffLedger
from jarvis.agents.registry import AgentRegistry
from jarvis.agents.sandbox import ContainerTestVerifier
from jarvis.agents.verify import NoVerifier, UnsandboxedTestVerifier, Verifier, repo_head, repo_is_clean
from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker
from jarvis.policy.store import DpapiKeyFile, EphemeralKey, KeyProvider, SqliteApprovalStore
from jarvis.providers.health import FAILURE_KINDS, OwnerNotifications, ProviderHealth


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis.agents.cli")
    ap.add_argument("--root", type=Path, default=Path("var/jarvis"), help="JARVIS state root (under ./var)")
    ap.add_argument("--repo", type=Path, default=Path("."), help="repository root shared by reference")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--from", dest="source", default="claude_code")
    ex.add_argument("--to", dest="target", required=True)
    ex.add_argument("--role", default="code_review")
    ex.add_argument("--objective", required=True)
    ex.add_argument("--input", action="append", default=[])
    ex.add_argument("--query", default="", help="approved-memory search for context excerpts")
    ex.add_argument("--decision", action="append", default=[])
    ex.add_argument("--test", action="append", default=[])
    ex.add_argument("--allow-edit", action="store_true", help="grant edit_repo (owner decision)")
    ing = sub.add_parser("ingest")
    ing.add_argument("handoff_id")
    ing.add_argument("report", type=Path)
    how = ing.add_mutually_exclusive_group()
    how.add_argument("--verify-container", action="store_true",
                     help="re-run acceptance tests in the Docker sandbox (no network, read-only, unprivileged)")
    how.add_argument("--verify-unsandboxed", action="store_true",
                     help="re-run acceptance tests in a normal process (NOT a sandbox) from the recorded commit")
    ing.add_argument("--commit", default=None,
                     help="with --verify-container: full commit id to verify (e.g. the agent's result commit "
                          "after you reviewed its diff); default is the commit recorded at handoff time")
    dec = sub.add_parser("decide")
    dec.add_argument("handoff_id")
    dec.add_argument("decision", choices=["accept", "reject"])
    dec.add_argument("--note", default="")
    sub.add_parser("list")
    cn = sub.add_parser("cancel", help="owner withdraws a handoff that has not been returned yet")
    cn.add_argument("handoff_id")
    cn.add_argument("--reason", required=True)
    wr = sub.add_parser("write", help="write the work order for an already issued handoff (e.g. after reroute)")
    wr.add_argument("handoff_id")
    fl = sub.add_parser("fail", help="record that the target agent hit a limit/failure")
    fl.add_argument("handoff_id")
    fl.add_argument("kind", choices=sorted(FAILURE_KINDS))
    fl.add_argument("--retry-after-minutes", type=float, default=None)
    fl.add_argument("--detail", default="")
    sub.add_parser("resume", help="re-plan waiting handoffs")
    sub.add_parser("health")
    rs = sub.add_parser("reset", help="owner clears a provider block")
    rs.add_argument("provider")
    rs.add_argument("--note", required=True)
    nt = sub.add_parser("notifications")
    nt.add_argument("--mark-read", action="store_true")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    if Path("var").resolve() not in root.parents:
        print("refusing: --root must be under ./var", file=sys.stderr)
        return 2
    registry = AgentRegistry()
    broker = MemoryBroker(JarvisPaths(root), PolicyBroker())
    try:
        key: KeyProvider = DpapiKeyFile(root / "state" / "policy.key") if sys.platform == "win32" else EphemeralKey()
        policy = PolicyBroker(store=SqliteApprovalStore(broker.state), key=key)
        ledger = HandoffLedger(broker.state, registry, broker, policy=policy)
        health = ProviderHealth(broker.state)
        notes = OwnerNotifications(broker.state)
        planner = FailoverPlanner(ledger, health, notes)
        if args.cmd == "export":
            ctx = ContextBuilder(broker, args.repo.resolve())
            target = registry.get(args.target)
            pack = ctx.pack(args.query, target) if args.query else None
            tools = ("read_repo", "edit_repo", "run_tests") if args.allow_edit else ("read_repo", "run_tests")
            env = build_envelope(
                source_agent=args.source, target_agent=args.target, objective=args.objective,
                model_role=args.role, now=ledger.clock(), allowed_tools=tools,
                inputs=tuple(ctx.repo_input(i) for i in args.input) + (pack.inputs if pack else ()),
                context=pack.items if pack else (), prior_decisions=tuple(args.decision),
                acceptance_tests=tuple(args.test))
            repo = args.repo.resolve()
            head = repo_head(repo)
            hid = ledger.create(env, repo_head=head)
            path = export_handoff(ledger, hid, root / "handoffs")
            print(f"handoff {hid}\nwork order: {path}\nrepository commit: {head or 'not a git checkout'}")
            if head and not repo_is_clean(repo):
                print("note: uncommitted changes are NOT part of this handoff; verification uses the recorded commit")
            if pack and pack.excluded:
                print("excluded from context:", *pack.excluded, sep="\n  ")
        elif args.cmd == "ingest":
            verifier: Verifier = NoVerifier()
            if args.commit and not args.verify_container:
                print("--commit is only meaningful with --verify-container", file=sys.stderr)
                return 2
            if args.verify_container:
                cfg = root / "state" / "sandbox.json"
                if not cfg.exists():
                    print("no sandbox image configured; run: python -m jarvis.agents.sandbox_build build",
                          file=sys.stderr)
                    return 2
                commit = args.commit or ledger.repo_head(args.handoff_id)
                print(f"verifying commit {commit} in the container sandbox")
                verifier = ContainerTestVerifier(args.repo.resolve(), commit=commit,
                                                 image_id=json.loads(cfg.read_text(encoding="utf-8"))["image_id"])
            if args.verify_unsandboxed:
                if not _confirm(f"Run acceptance tests WITHOUT a sandbox for {args.handoff_id}?", args.handoff_id):
                    return 3
                verifier = UnsandboxedTestVerifier(args.repo.resolve(),
                                                   expected_head=ledger.repo_head(args.handoff_id),
                                                   owner_acknowledged_unsandboxed=True)
            ctx = ContextBuilder(broker, args.repo.resolve())
            outcome = ledger.ingest_report(args.handoff_id, args.report.read_text(encoding="utf-8"), verifier,
                                           input_checker=ctx.stale_inputs)
            print(f"verdict: {outcome.verdict}")
            for r in outcome.reasons:
                print(f"  - {r}")
            for v in outcome.verifications:
                print(f"  verify {v.outcome}: {v.command}")
                if v.cleanup == "unknown":
                    print(f"  WARNING {v.tail.splitlines()[0]}")
            if outcome.staged_memory_ids:
                print("proposed memories staged in 00-Inbox:", *outcome.staged_memory_ids)
            print("owner decision needed: jarvis.agents.cli decide <id> accept|reject")
        elif args.cmd == "decide":
            if not _history_intact(broker, ledger, args.handoff_id):
                return 4
            accept = args.decision == "accept"
            proposal = ledger.decision_proposal(args.handoff_id, accept)
            for verdict, reasons in broker.state.query(
                    "SELECT verdict, reasons FROM agent_reports WHERE handoff_id=? ORDER BY created_at DESC LIMIT 1",
                    (args.handoff_id,)):
                print(f"JARVIS verdict: {verdict}\n{reasons}")
            if not _confirm(f"Record owner decision '{args.decision}' for {args.handoff_id}?", args.handoff_id):
                return 3
            approval = OwnerApprovalChannel(policy).approve(proposal, ttl=timedelta(minutes=2))
            ledger.owner_decide(args.handoff_id, accept, approval, args.note)
            print(f"{args.handoff_id}: {args.decision}ed")
        elif args.cmd == "cancel":
            if not args.reason.strip():
                print("refusing: --reason must not be empty", file=sys.stderr)
                return 2
            if not _confirm(f"Cancel handoff {args.handoff_id}? A cancelled handoff cannot be reopened.",
                            args.handoff_id):
                return 3
            ledger.cancel(args.handoff_id, "owner", args.reason)
            print(f"{args.handoff_id}: cancelled")
        elif args.cmd == "write":
            print(f"work order: {export_handoff(ledger, args.handoff_id, root / 'handoffs')}")
        elif args.cmd == "fail":
            retry = (ledger.clock() + timedelta(minutes=args.retry_after_minutes)
                     if args.retry_after_minutes is not None else None)
            _print_result(planner.on_failure(args.handoff_id, args.kind, args.detail, retry))
        elif args.cmd == "resume":
            for res in planner.resume_waiting():
                _print_result(res)
        elif args.cmd == "health":
            for profile in sorted(registry.all(), key=lambda p: p.agent_id):
                authorized = profile.owner_allowed and profile.channel != "disabled" and not profile.billable
                st = health.status(profile.agent_id)
                until = f" until {st.until.isoformat()}" if st.until else ""
                state = f"{st.state}{' (' + str(st.reason) + ')' if st.reason else ''}{until}"
                use = health.usage(profile.agent_id)
                usage = use.total if use.calls else "no usage recorded"
                print(f"{profile.agent_id:14} {'authorized' if authorized else 'disabled':10} {state}"
                      f"  usage: {usage}  quota: {profile.quota}")
        elif args.cmd == "reset":
            health.owner_reset(args.provider, args.note)
            print(f"{args.provider}: block cleared by owner")
        elif args.cmd == "notifications":
            for nid, kind, subject, body, ref in notes.unread():
                print(f"[{kind}] {subject}\n  {body}\n  ref={ref}")
                if args.mark_read:
                    notes.mark_read(nid)
        else:
            for hid, target, state, exp in broker.state.query(
                    "SELECT handoff_id, target_agent, state, expires_at FROM handoffs ORDER BY created_at"):
                print(f"{hid}  {target:12} {state:9} expires {exp}")
    finally:
        broker.close()
    return 0


def _history_intact(broker: MemoryBroker, ledger: HandoffLedger, handoff_id: str) -> bool:
    """Refuse an owner decision when the audit chain or the handoff's event log was altered."""
    if not broker.state.verify_audit_chain():
        print("refusing: the audit chain does not verify (possible tampering)", file=sys.stderr)
        return False
    problems = ledger.event_mismatches(handoff_id)
    for p in problems:
        print(f"refusing: handoff history differs from the audit chain: {p}", file=sys.stderr)
    legacy = ledger.unsealed_reasons(handoff_id)
    if legacy and not problems:
        print(f"note: {legacy} earlier transition reason(s) predate reason sealing and are unverifiable "
              "(state and actor were checked)")
    return not problems


def _confirm(question: str, handoff_id: str) -> bool:
    """Interactive owner confirmation that refuses piped or scripted input.

    This blocks casual automation; it is NOT authentication against code running
    as the same OS user (see docs/decisions/ADR-0002-owner-authority-and-test-isolation.md).
    """
    if not sys.stdin.isatty():
        print("refusing: this step needs an interactive owner confirmation (stdin is not a terminal)",
              file=sys.stderr)
        return False
    expected = handoff_id[:8]
    answer = input(f"{question}\nType the first 8 characters of the handoff id ({expected}) to confirm: ")
    if answer.strip() != expected:
        print("not confirmed", file=sys.stderr)
        return False
    return True


def _print_result(res: FailoverResult) -> None:
    if res.action == "rerouted":
        print(f"{res.original_id}: rerouted to {res.new_target} as {res.new_handoff_id}")
        print("  next: jarvis.agents.cli write", res.new_handoff_id)
    else:
        print(f"{res.original_id}: {res.action}")
    for agent, why in res.rejected.items():
        print(f"  {agent}: {why}")


if __name__ == "__main__":
    raise SystemExit(main())
