from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker


def make_link(target: Path, link: Path) -> str:
    """Create a symlink, or a junction when symlinks need privileges. Returns kind."""
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
        return "symlink"
    except OSError:
        if os.name == "nt" and target.is_dir():
            import _winapi

            try:
                _winapi.CreateJunction(str(target), str(link))
            except OSError as exc:  # e.g. a sandboxed reviewer environment
                raise unittest.SkipTest(f"cannot create a junction here: {exc}") from exc
            return "junction"
        raise unittest.SkipTest("cannot create symlink or junction here")


def can_symlink(tmp: Path) -> bool:
    probe = tmp / "probe-link"
    try:
        os.symlink(tmp, probe, target_is_directory=True)
    except OSError:
        return False
    probe.unlink()
    return True


class BrokerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis-test-"))
        self.root = self.tmp / "jarvis"
        self.policy = PolicyBroker()
        self.owner = OwnerApprovalChannel(self.policy)
        self.broker = MemoryBroker(JarvisPaths(self.root), self.policy)

    def tearDown(self) -> None:
        self.broker.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def capture_and_approve(self, text: str, title: str = "note") -> str:
        doc = self.broker.capture(text, title)
        packet = self.broker.stage(doc)
        self.broker.promote(packet, self.owner.approve(packet.proposal()))
        return doc

    def vault_text(self) -> str:
        parts = []
        for p in self.broker.paths.vault.rglob("*"):
            if p.is_file():
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
        return "\n".join(parts)

    def db_bytes(self) -> bytes:
        data = b""
        for suffix in ("", "-wal"):
            p = Path(str(self.broker.paths.db) + suffix)
            if p.exists():
                data += p.read_bytes()
        return data
