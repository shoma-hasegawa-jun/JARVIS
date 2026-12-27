from __future__ import annotations

import hashlib
import json
import shutil
import unittest
import zipfile
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.policy.broker import PolicyBroker
from jarvis.storage.backup import BackupError, create_backup, restore_backup
from tests.helpers import BrokerTestCase

PASS = "test-only passphrase 0001"  # fixture value, not a real secret


def tree_hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


class BackupRestoreTests(BrokerTestCase):
    def _populate(self) -> list[str]:
        ids = [self.capture_and_approve(f"backup fact {i} について", f"fact {i}") for i in range(3)]
        self.broker.capture("still in inbox", "pending")
        return ids

    def _backup(self, passphrase: str | None = PASS) -> Path:
        return create_backup(self.broker.paths.vault, self.broker.state, self.tmp / "backups",
                             passphrase, allow_plaintext=passphrase is None).path

    def test_encrypted_backup_delete_restore_roundtrip(self) -> None:
        ids = self._populate()
        before = tree_hashes(self.broker.paths.vault)
        result = create_backup(self.broker.paths.vault, self.broker.state, self.tmp / "backups", PASS)
        self.assertTrue(result.encrypted)
        self.assertEqual(result.path.suffix, ".jbak")
        self.assertGreaterEqual(result.file_count, 6)

        # Simulate loss of the whole vault + state.
        self.broker.close()
        shutil.rmtree(self.root)
        self.assertFalse(self.root.exists())

        n = restore_backup(result.path, self.root, PASS)
        self.assertEqual(n, result.file_count)
        self.assertEqual(tree_hashes(self.root / "vault"), before)

        self.broker = MemoryBroker(JarvisPaths(self.root), PolicyBroker())
        hits = self.broker.search("backup fact")
        self.assertEqual(sorted(h.doc_id for h in hits), sorted(ids))
        self.assertTrue(all(not h.stale for h in hits))
        self.assertTrue(self.broker.state.verify_audit_chain())

    def test_encrypted_file_contains_no_plaintext(self) -> None:
        self._populate()
        blob = self._backup().read_bytes()
        for needle in [b"backup fact", "について".encode(), b"MANIFEST", b"03-Knowledge", b"PK\x03\x04"]:
            self.assertNotIn(needle, blob)

    def test_wrong_or_missing_passphrase_rejected(self) -> None:
        self._populate()
        path = self._backup()
        with self.assertRaises(BackupError):
            restore_backup(path, self.tmp / "r1", "a different passphrase")
        with self.assertRaises(BackupError):
            restore_backup(path, self.tmp / "r2", None)
        self.assertFalse((self.tmp / "r1").exists())

    def test_modified_ciphertext_or_header_rejected(self) -> None:
        self._populate()
        path = self._backup()
        blob = bytearray(path.read_bytes())
        for offset in (10, len(blob) // 2, len(blob) - 1):  # KDF header, body, GCM tag
            with self.subTest(offset=offset):
                bad = bytearray(blob)
                bad[offset] ^= 0x01
                p = self.tmp / f"bad-{offset}.jbak"
                p.write_bytes(bytes(bad))
                with self.assertRaises(BackupError):
                    restore_backup(p, self.tmp / f"r-{offset}", PASS)

    def test_plaintext_requires_explicit_opt_in_and_short_passphrase_rejected(self) -> None:
        with self.assertRaises(BackupError):
            create_backup(self.broker.paths.vault, self.broker.state, self.tmp / "b", None)
        with self.assertRaises(BackupError):
            create_backup(self.broker.paths.vault, self.broker.state, self.tmp / "b", "short")

    def test_restore_refuses_non_empty_target(self) -> None:
        self._populate()
        path = self._backup()
        with self.assertRaises(BackupError):
            restore_backup(path, self.root, PASS)  # live data must never be overwritten

    def test_tampered_inner_archive_rejected_before_writing(self) -> None:
        self._populate()
        plain = self._backup(None)
        tampered = self.tmp / "tampered.zip"
        with zipfile.ZipFile(plain) as src, zipfile.ZipFile(tampered, "w") as dst:
            for info in src.infolist():
                data = src.read(info)
                if info.filename.startswith("vault/03-Knowledge/"):
                    data = data.replace(b"backup fact", b"poisoned fact")
                dst.writestr(info, data)
        target = self.tmp / "restore-tampered"
        with self.assertRaises(BackupError):
            restore_backup(tampered, target)
        self.assertFalse(target.exists() and any(target.iterdir()))

    def test_zip_slip_rejected(self) -> None:
        evil = self.tmp / "evil.zip"
        payload = b"pwned"
        manifest = {"format": "jarvis-backup/1", "files": {"../escape.txt": hashlib.sha256(payload).hexdigest()}}
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../escape.txt", payload)
            zf.writestr("MANIFEST.json", json.dumps(manifest))
        with self.assertRaises(BackupError):
            restore_backup(evil, self.tmp / "restore-evil")
        self.assertFalse((self.tmp / "escape.txt").exists())

    def test_forget_lists_encrypted_backups_as_residual(self) -> None:
        doc = self.capture_and_approve("residual check")
        self.broker.paths.backups.mkdir(parents=True, exist_ok=True)
        create_backup(self.broker.paths.vault, self.broker.state, self.broker.paths.backups, PASS)
        proposal = self.broker.forget_proposal(doc)
        report = self.broker.forget(proposal, self.owner.approve(proposal))
        self.assertTrue(any(p.endswith(".jbak") for p in report.residual_copies))

    def test_audit_tamper_detected(self) -> None:
        self._populate()
        self.assertTrue(self.broker.state.verify_audit_chain())
        self.broker.state.raw_execute("UPDATE audit_events SET actor='attacker' WHERE seq=2")
        self.assertFalse(self.broker.state.verify_audit_chain())

    def test_audit_deletion_detected(self) -> None:
        self._populate()
        self.broker.state.raw_execute("DELETE FROM audit_events WHERE seq=3")
        self.assertFalse(self.broker.state.verify_audit_chain())


if __name__ == "__main__":
    unittest.main()
