from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from jarvis.security.paths import PathPolicyError, VaultFS
from tests.helpers import BrokerTestCase, can_symlink, make_link


class TraversalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-path-"))
        self.vault = self.tmp / "vault"
        self.outside = self.tmp / "outside"
        self.outside.mkdir()
        (self.outside / "secret.md").write_text("outside data", encoding="utf-8")
        self.fs = VaultFS(self.vault)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rejects_traversal_variants(self) -> None:
        bad = [
            "../outside/secret.md", "..\\outside\\secret.md", "00-Inbox/../../outside/secret.md",
            "/etc/passwd", "\\\\server\\share\\x.md", "C:/Windows/win.ini", "C:secret.md",
            "note.md:stream", "NUL", "con.md", "a/<b>.md", "trailing. ", "", "   ", "a\x00b",
            "//?/C:/x",
            # stays inside the vault after resolution, but parent refs are still refused
            "00-Inbox/../03-Knowledge/x.md",
        ]
        for rel in bad:
            with self.subTest(rel=rel), self.assertRaises(PathPolicyError):
                self.fs.resolve(rel)

    def test_accepts_normal_paths(self) -> None:
        p = self.fs.resolve("03-Knowledge/ノート.md")
        self.assertEqual(p.parent.name, "03-Knowledge")
        self.assertEqual(self.fs.resolve("./a/./b.md"), self.fs.root / "a" / "b.md")

    def test_directory_link_inside_vault_is_rejected(self) -> None:
        kind = make_link(self.outside, self.vault / "escape")
        with self.assertRaises(PathPolicyError, msg=kind):
            self.fs.resolve("escape/secret.md")
        with self.assertRaises(PathPolicyError):
            self.fs.resolve("escape")

    def test_link_pointing_inside_vault_is_still_rejected(self) -> None:
        """A junction that resolves inside the vault must not bypass the policy layer."""
        (self.vault / "03-Knowledge").mkdir()
        make_link(self.vault / "03-Knowledge", self.vault / "alias")
        with self.assertRaises(PathPolicyError):
            self.fs.resolve("alias/note.md")

    def test_file_symlink_inside_vault_is_rejected(self) -> None:
        if not can_symlink(self.tmp):
            self.skipTest("file symlinks need Windows Developer Mode or admin; directory junction test covers escape")
        os.symlink(self.outside / "secret.md", self.vault / "link.md")
        with self.assertRaises(PathPolicyError):
            self.fs.resolve("link.md")

    def test_vault_root_link_is_rejected(self) -> None:
        link = self.tmp / "vault-link"
        make_link(self.outside, link)
        with self.assertRaises(PathPolicyError):
            VaultFS(link)


class BrokerPathTests(BrokerTestCase):
    def test_non_uuid_ids_are_rejected(self) -> None:
        for bad in ["../../outside", "00-Inbox/x", "C:\\x", "", "ABCDEF00-0000-0000-0000-000000000000"]:
            with self.subTest(bad=bad), self.assertRaises(PathPolicyError):
                self.broker.stage(bad)

    def test_inbox_replaced_by_junction_is_not_followed(self) -> None:
        doc = self.broker.capture("harmless text", "t")
        outside = self.tmp / "elsewhere"
        outside.mkdir()
        inbox = self.broker.paths.vault / "00-Inbox"
        shutil.rmtree(inbox)
        make_link(outside, inbox)
        with self.assertRaises(PathPolicyError):
            self.broker.stage(doc)
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
