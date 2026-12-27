from __future__ import annotations

import json
import unittest

from jarvis.memory.broker import SecretDetected
from jarvis.security.scanners import scan_secrets
from tests.helpers import BrokerTestCase

# Fake values constructed for tests; none are real credentials.
FAKE_SECRETS = {
    "anthropic_key": "sk-ant-api03-" + "A1b2C3d4E5f6G7h8I9j0" * 2,
    "aws_access_key": "AKIA" + "ABCDEFGHIJKLMNOP",
    "github_token": "ghp_" + "a" * 36,
    "private_key_block": "-----BEGIN RSA PRIVATE KEY-----\nMIIEow...\n-----END RSA PRIVATE KEY-----",
    "assigned_credential": "password: hunter2hunter2",
    "credit_card_like": "4111 1111 1111 1111",
    "groq_key": "gsk_" + "Z" * 40,
    "ja_password": "パスワード：abcd1234xyz",
}


class SecretTests(BrokerTestCase):
    def test_each_secret_is_rejected_and_never_persisted(self) -> None:
        for kind, secret in FAKE_SECRETS.items():
            with self.subTest(kind=kind):
                with self.assertRaises(SecretDetected):
                    self.broker.capture(f"My note about setup.\n{secret}\nend", f"setup {kind}")
                self.assertNotIn(secret, self.vault_text())
                self.assertNotIn(secret.encode("utf-8"), self.db_bytes())
        self.assertEqual(list((self.broker.paths.vault / "00-Inbox").iterdir()), [])
        rejected = [e for e in self.broker.state.audit_events() if e["action"] == "memory.secret_rejected"]
        self.assertEqual(len(rejected), len(FAKE_SECRETS))
        for e in rejected:
            self.assertEqual(set(json.loads(e["details"])), {"kinds"})

    def test_secret_in_title_is_rejected(self) -> None:
        with self.assertRaises(SecretDetected):
            self.broker.capture("body", FAKE_SECRETS["github_token"])

    def test_secret_added_by_hand_in_inbox_blocks_staging(self) -> None:
        doc = self.broker.capture("clean text", "t")
        path = self.broker.paths.vault / "00-Inbox" / f"{doc}.md"
        path.write_text(path.read_text(encoding="utf-8") + "\napi_key = abcdef123456\n", encoding="utf-8")
        with self.assertRaises(SecretDetected):
            self.broker.stage(doc)
        self.assertFalse((self.broker.paths.vault / "90-Quarantine" / f"{doc}.md").exists())

    def test_declared_secret_sensitivity_rejected(self) -> None:
        with self.assertRaises(SecretDetected):
            self.broker.capture("text", "t", sensitivity="secret")

    def test_non_secrets_pass(self) -> None:
        self.assertEqual(scan_secrets("Order 1234 5678 shipped; the password policy is documented."), [])

    def test_pii_raises_sensitivity_to_private(self) -> None:
        doc = self.broker.capture("Contact: taro@example.com", "contact")
        row = self.broker.state.get(doc)
        assert row is not None
        self.assertEqual(row.sensitivity, "private")


if __name__ == "__main__":
    unittest.main()
