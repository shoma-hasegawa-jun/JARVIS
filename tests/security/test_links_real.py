"""Link-escape defenses exercised with links created for real (no mocks).

- Hard links: creatable on NTFS without privileges; not reparse points.
- WSL symlinks: created by `ln -s` inside WSL on the Windows drive. Windows
  Python reports them as reparse points (IO_REPARSE_TAG_LX_SYMLINK) but
  `os.path.islink()` returns False and `Path.resolve()` does not follow them,
  so only the reparse-attribute check stops them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.policy.broker import PolicyBroker
from jarvis.security.paths import PathPolicyError, VaultFS, is_reparse_point
from jarvis.storage.backup import create_backup, restore_backup

PASS = "test-only passphrase 0002"


def to_wsl(path: Path) -> str:
    p = path.resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def hardlink(target: Path, link: Path) -> None:
    """Create a hard link or skip: a refused link says nothing about the defense under test."""
    try:
        os.link(target, link)
    except OSError as exc:  # e.g. WinError 5 inside a reviewer's sandbox
        raise unittest.SkipTest(f"cannot create a hard link here: {exc}") from exc


def wsl_ln(target: Path, link: Path) -> bool:
    """Create a symlink from inside WSL. Returns False if WSL is unusable."""
    if sys.platform != "win32" or shutil.which("wsl.exe") is None:
        return False
    try:
        proc = subprocess.run(["wsl.exe", "-e", "ln", "-s", to_wsl(target), to_wsl(link)],
                              capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and os.path.lexists(link)


class LinkCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-links-"))
        self.outside = self.tmp / "outside"
        self.outside.mkdir()
        self.policy = PolicyBroker()
        self.broker = MemoryBroker(JarvisPaths(self.tmp / "jarvis"), self.policy)
        self.vault = self.broker.paths.vault

    def tearDown(self) -> None:
        self.broker.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _inbox_note_with_outside_payload(self) -> tuple[str, Path, Path]:
        doc = self.broker.capture("harmless", "t")
        inbox = self.vault / "00-Inbox" / f"{doc}.md"
        payload = self.outside / "payload.md"
        payload.write_text(inbox.read_text(encoding="utf-8").replace("harmless", "OUTSIDE DATA"),
                           encoding="utf-8")
        inbox.unlink()
        return doc, inbox, payload


class HardLinkTests(LinkCase):
    def test_hardlinked_note_cannot_pull_outside_content_into_memory(self) -> None:
        doc, inbox, payload = self._inbox_note_with_outside_payload()
        hardlink(payload, inbox)
        self.assertEqual(os.stat(inbox).st_nlink, 2)
        with self.assertRaises(PathPolicyError):
            self.broker.stage(doc)
        self.assertEqual(list((self.vault / "90-Quarantine").iterdir()), [])
        self.assertIn("OUTSIDE DATA", payload.read_text(encoding="utf-8"), "outside file untouched")

    def test_vaultfs_rejects_hardlinked_file(self) -> None:
        target = self.outside / "x.md"
        target.write_text("x", encoding="utf-8")
        hardlink(target, self.vault / "03-Knowledge" / "x.md")
        with self.assertRaises(PathPolicyError):
            VaultFS(self.vault).resolve("03-Knowledge/x.md")

    def test_backup_excludes_hardlinked_files(self) -> None:
        target = self.outside / "leak.md"
        target.write_text("OUTSIDE ONLY", encoding="utf-8")
        hardlink(target, self.vault / "03-Knowledge" / "leak.md")
        result = create_backup(self.vault, self.broker.state, self.tmp / "b", PASS)
        restored = self.tmp / "r"
        restore_backup(result.path, restored, PASS)
        self.assertFalse((restored / "vault" / "03-Knowledge" / "leak.md").exists())


@unittest.skipUnless(sys.platform == "win32", "WSL symlink check is Windows-specific")
class WslSymlinkTests(LinkCase):
    def setUp(self) -> None:
        super().setUp()
        probe_target = self.outside / "probe.txt"
        probe_target.write_text("p", encoding="utf-8")
        if not wsl_ln(probe_target, self.tmp / "probe-link"):
            self.skipTest("WSL is not available to create a real symlink")

    def test_wsl_file_symlink_is_a_reparse_point_not_followed_by_islink(self) -> None:
        link = self.tmp / "probe-link"
        self.assertFalse(os.path.islink(link), "documents why islink() alone is insufficient")
        self.assertTrue(is_reparse_point(link))

    def test_wsl_file_symlink_in_inbox_is_rejected(self) -> None:
        doc, inbox, payload = self._inbox_note_with_outside_payload()
        self.assertTrue(wsl_ln(payload, inbox))
        with self.assertRaises(PathPolicyError):
            self.broker.stage(doc)
        self.assertEqual(list((self.vault / "90-Quarantine").iterdir()), [])

    def test_wsl_directory_symlink_is_rejected(self) -> None:
        (self.outside / "notes").mkdir()
        (self.outside / "notes" / "a.md").write_text("outside", encoding="utf-8")
        self.assertTrue(wsl_ln(self.outside / "notes", self.vault / "escape"))
        with self.assertRaises(PathPolicyError):
            VaultFS(self.vault).resolve("escape/a.md")

    def test_backup_skips_wsl_symlinks(self) -> None:
        outside_note = self.outside / "outside.md"
        outside_note.write_text("OUTSIDE ONLY", encoding="utf-8")
        self.assertTrue(wsl_ln(outside_note, self.vault / "03-Knowledge" / "link.md"))
        result = create_backup(self.vault, self.broker.state, self.tmp / "b", PASS)
        restored = self.tmp / "r"
        restore_backup(result.path, restored, PASS)
        self.assertFalse((restored / "vault" / "03-Knowledge" / "link.md").exists())


if __name__ == "__main__":
    unittest.main()
