"""Owner cancellation of handoffs that have not been returned."""

from __future__ import annotations

import io
import json
import unittest
from typing import Any
from unittest import mock

from jarvis.agents import cli
from jarvis.agents.ledger import HandoffStateError
from tests.handoff_fixtures import FakeVerifier, HandoffTestCase


class CancelTests(HandoffTestCase):
    def test_cancel_exported_records_reason_and_audit(self) -> None:
        hid, _, _ = self.exported()
        self.ledger.cancel(hid, "owner", "work order contained a wrong prior decision")
        self.assertEqual(self.ledger.load(hid)[2], "cancelled")
        events = self.ledger.events(hid)
        self.assertEqual(events[-1][1:3], ("cancelled", "owner"))
        self.assertIn("wrong prior decision", events[-1][3])
        audits = self.broker.state.query("SELECT details FROM audit_events WHERE target=? AND action=?",
                                         (hid, "handoff.transition"))
        self.assertIn("cancelled", [json.loads(a[0])["to"] for a in audits])

    def test_reason_is_sealed_in_audit_chain(self) -> None:
        # [Codex P2, review 0d4923b2] the reason used to live only in handoff_events
        hid, _, _ = self.exported()
        self.ledger.cancel(hid, "owner", "superseded by a corrected order")
        details = [json.loads(a["details"]) for a in self.broker.state.audit_events()
                   if a["target"] == hid and a["action"] == "handoff.transition"]
        self.assertEqual(details[-1]["reason"], "superseded by a corrected order")
        self.assertEqual(self.ledger.event_mismatches(hid), [])

    def test_tampered_event_reason_is_detected(self) -> None:
        hid, _, _ = self.exported()
        self.ledger.cancel(hid, "owner", "superseded")
        self.broker.state.transaction(lambda c: c.execute(
            "UPDATE handoff_events SET reason='harmless' WHERE handoff_id=? AND to_state='cancelled'", (hid,)))
        self.assertTrue(self.broker.state.verify_audit_chain(), "the chain itself is untouched")
        self.assertTrue(any("reason differs" in p for p in self.ledger.event_mismatches(hid)))
        self.assertFalse(cli._history_intact(self.broker, self.ledger, hid))

    def test_tampered_audit_reason_breaks_the_chain(self) -> None:
        hid, _, _ = self.exported()
        self.ledger.cancel(hid, "owner", "superseded")
        self.broker.state.transaction(lambda c: c.execute(
            "UPDATE audit_events SET details=replace(details, 'superseded', 'harmless') WHERE target=?", (hid,)))
        self.assertFalse(self.broker.state.verify_audit_chain())
        self.assertFalse(cli._history_intact(self.broker, self.ledger, hid))

    def test_dropped_or_state_altered_events_are_detected(self) -> None:
        hid, _, _ = self.exported()
        self.ledger.cancel(hid, "owner", "superseded")
        self.broker.state.transaction(lambda c: c.execute(
            "UPDATE handoff_events SET actor='jarvis' WHERE handoff_id=? AND to_state='cancelled'", (hid,)))
        self.assertTrue(self.ledger.event_mismatches(hid))
        self.broker.state.transaction(lambda c: c.execute(
            "DELETE FROM handoff_events WHERE handoff_id=? AND to_state='cancelled'", (hid,)))
        self.assertTrue(any("audit entries" in p for p in self.ledger.event_mismatches(hid)))

    def test_legacy_unsealed_reasons_are_counted_not_claimed_verified(self) -> None:
        # [Codex review 28ea4460, informational] old entries have no "reason" key
        hid, _, _ = self.exported()
        self.assertEqual(self.ledger.unsealed_reasons(hid), 0)

        def strip_reason(c: Any) -> None:
            rows = c.execute("SELECT seq, details FROM audit_events WHERE target=? AND action=?",
                             (hid, "handoff.transition")).fetchall()
            for seq, details in rows:
                d = json.loads(details)
                d.pop("reason", None)
                c.execute("UPDATE audit_events SET details=? WHERE seq=?", (json.dumps(d), seq))

        self.broker.state.transaction(strip_reason)  # simulate a pre-sealing entry (chain not re-hashed)
        self.assertEqual(self.ledger.unsealed_reasons(hid), 1)
        self.assertEqual(self.ledger.event_mismatches(hid), [], "state and actor still match")

    def test_late_report_for_cancelled_handoff_is_refused(self) -> None:
        hid, env, digest = self.exported()
        self.ledger.cancel(hid, "owner", "superseded")
        with self.assertRaises(HandoffStateError):
            self.ingest(hid, self.report(env, digest), FakeVerifier("passed"))

    def test_cancel_requires_reason(self) -> None:
        hid, _, _ = self.exported()
        for blank in ["", "   "]:
            with self.subTest(reason=blank), self.assertRaises(ValueError):
                self.ledger.cancel(hid, "owner", blank)
        self.assertEqual(self.ledger.load(hid)[2], "exported")

    def test_returned_and_final_handoffs_cannot_be_cancelled(self) -> None:
        hid, env, digest = self.exported()
        self.ingest(hid, self.report(env, digest), FakeVerifier("passed"))
        with self.assertRaises(HandoffStateError):
            self.ledger.cancel(hid, "owner", "too late")
        self.assertEqual(self.ledger.load(hid)[2], "returned")

    def test_cancelled_is_terminal(self) -> None:
        hid, _, _ = self.exported()
        self.ledger.cancel(hid, "owner", "first")
        with self.assertRaises(HandoffStateError):
            self.ledger.cancel(hid, "owner", "again")
        with self.assertRaises(HandoffStateError):
            self.ledger.transition(hid, "exported", "owner", "reopen")


class CancelCliTests(unittest.TestCase):
    def test_cli_refuses_without_terminal(self) -> None:
        with mock.patch("sys.stdin", io.StringIO("12345678\n")), \
                mock.patch("jarvis.agents.cli.HandoffLedger") as ledger_cls, \
                mock.patch("jarvis.agents.cli.MemoryBroker"), mock.patch("jarvis.agents.cli.DpapiKeyFile"), \
                mock.patch("jarvis.agents.cli.SqliteApprovalStore"), mock.patch("jarvis.agents.cli.PolicyBroker"):
            code = cli.main(["--root", "var/jarvis-test-cancel", "cancel", "12345678-x", "--reason", "r"])
        self.assertEqual(code, 3)
        ledger_cls.return_value.cancel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
