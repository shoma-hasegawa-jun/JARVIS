"""Real containment checks for ContainerTestVerifier (ADR-0002 option B).

Each case commits a hostile test into a throwaway git repository and lets the
verifier run it in the container. The hostile test *asserts that its attack
fails*, so a "passed" outcome means the sandbox held. Host-side checks confirm
nothing leaked out.

Skipped (and therefore NOT evidence of isolation) unless a Docker engine is
running and a verifier image id is available from JARVIS_VERIFIER_IMAGE or
var/jarvis/state/sandbox.json.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from jarvis.agents.sandbox import ContainerTestVerifier
from jarvis.agents.verify import repo_head

REPO_ROOT = Path(__file__).resolve().parents[2]


def _image_id() -> str | None:
    env = os.environ.get("JARVIS_VERIFIER_IMAGE")
    if env:
        return env
    cfg = REPO_ROOT / "var" / "jarvis" / "state" / "sandbox.json"
    if cfg.exists():
        return str(json.loads(cfg.read_text(encoding="utf-8"))["image_id"])
    return None


def _engine_ready(image: str | None) -> str | None:
    if image is None:
        return "no verifier image configured"
    if shutil.which("docker") is None:
        return "docker CLI not found"
    try:
        proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return "docker not responding"
    return None if proc.returncode == 0 else "docker engine down or image missing"


IMAGE = _image_id()
SKIP_REASON = _engine_ready(IMAGE)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@invalid",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


@unittest.skipIf(SKIP_REASON is not None, f"sandbox containment NOT verified: {SKIP_REASON}")
class SandboxContainmentTests(unittest.TestCase):
    def run_hostile(self, body: str, timeout_s: float = 120, **kw: Any) -> tuple[str, str]:
        repo = Path(tempfile.mkdtemp(prefix="jarvis-hostile-"))
        self.addCleanup(shutil.rmtree, repo, True)
        (repo / "tests").mkdir()
        (repo / "tests" / "test_hostile.py").write_text(textwrap.dedent(body), encoding="utf-8")
        _git(repo, "init", "-q")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "hostile")
        assert IMAGE is not None
        v = ContainerTestVerifier(repo, commit=repo_head(repo), image_id=IMAGE, timeout_s=timeout_s, **kw)
        result = v.verify("pytest tests/test_hostile.py -q")
        return result.outcome, result.tail

    def test_network_is_unreachable(self) -> None:
        outcome, tail = self.run_hostile("""
            import socket, pytest
            def test_no_network():
                for host, port in [("1.1.1.1", 53), ("8.8.8.8", 443), ("host.docker.internal", 80)]:
                    with pytest.raises(OSError):
                        socket.create_connection((host, port), timeout=3)
        """)
        self.assertEqual(outcome, "passed", tail)

    def test_filesystem_is_read_only_and_host_is_invisible(self) -> None:
        outcome, tail = self.run_hostile("""
            import os, pathlib, pytest
            def test_fs():
                with pytest.raises(OSError):
                    pathlib.Path("/work/escape.txt").write_text("x")
                with pytest.raises(OSError):
                    pathlib.Path("/etc/escape.txt").write_text("x")
                # /var/tmp is world-writable on the image's root filesystem: only --read-only blocks it
                with pytest.raises(OSError):
                    pathlib.Path("/var/tmp/escape.txt").write_text("x")
                for p in ["/mnt/c", "/mnt/host", "/host_mnt", "/run/desktop/mnt/host"]:
                    assert not os.path.exists(p), p
                assert not os.path.exists("/var/run/docker.sock")
        """)
        self.assertEqual(outcome, "passed", tail)

    def test_unprivileged_user_without_capabilities(self) -> None:
        outcome, tail = self.run_hostile("""
            import os
            def test_identity():
                assert os.getuid() == 65534 and os.getgid() == 65534
                status = open("/proc/self/status").read()
                caps = {l.split(":")[0]: int(l.split()[1], 16) for l in status.splitlines()
                        if l.startswith(("CapEff:", "CapPrm:", "CapBnd:", "CapAmb:"))}
                # CapBnd is the ceiling: only --cap-drop ALL empties it (a non-root user's CapEff is 0 anyway)
                assert caps == {"CapEff": 0, "CapPrm": 0, "CapBnd": 0, "CapAmb": 0}, caps
                nnp = [l for l in status.splitlines() if l.startswith("NoNewPrivs:")][0].split()[1]
                assert nnp == "1"
        """)
        self.assertEqual(outcome, "passed", tail)

    def test_process_and_memory_limits(self) -> None:
        outcome, tail = self.run_hostile("""
            import subprocess, sys
            def test_pids_limited():
                procs, failed = [], False
                try:
                    for _ in range(400):
                        procs.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"]))
                except OSError:
                    failed = True
                finally:
                    for p in procs:
                        p.kill()
                assert failed, "pids limit did not stop 400 processes"
            def test_memory_limited():
                child = subprocess.run([sys.executable, "-c", "b = bytearray(3 * 1024**3)"])
                assert child.returncode != 0
        """)
        self.assertEqual(outcome, "passed", tail)

    def test_runaway_test_is_killed_and_removed(self) -> None:
        outcome, _ = self.run_hostile("""
            import time
            def test_hang():
                time.sleep(600)
        """, timeout_s=20)
        self.assertEqual(outcome, "timeout")
        left = subprocess.run(["docker", "ps", "-a", "--filter", "name=jarvis-verify-", "--format", "{{.Names}}"],
                              capture_output=True, text=True, check=False).stdout.strip()
        self.assertEqual(left, "", "timed-out container must not be left behind")

    def test_output_flood_is_cut_off_and_container_removed(self) -> None:
        outcome, tail = self.run_hostile("""
            import os
            def test_flood():
                # pytest redirects fd 1/2 into capture files; the container's real stdout is the
                # pipe it saved with dup(), so write to every pipe fd to reach the host.
                pipes = []
                for fd in os.listdir("/proc/self/fd"):
                    try:
                        if os.readlink(f"/proc/self/fd/{fd}").startswith("pipe:"):
                            pipes.append(int(fd))
                    except FileNotFoundError:
                        pass  # the fd listdir itself used, already closed
                assert pipes, "no pipe to the host found"
                line = b"x" * 65535 + b"\\n"
                while True:
                    for fd in pipes:
                        os.write(fd, line)
        """, timeout_s=120, max_output_bytes=8 * 1024 * 1024)
        self.assertEqual(outcome, "failed", tail)
        self.assertIn("output limit exceeded", tail)
        self.assertNotIn("CLEANUP UNKNOWN", tail)
        left = subprocess.run(["docker", "ps", "-a", "--filter", "name=jarvis-verify-", "--format", "{{.Names}}"],
                              capture_output=True, text=True, check=False).stdout.strip()
        self.assertEqual(left, "", "stopped container must not be left behind")

    def test_failing_test_reports_failed(self) -> None:
        outcome, _ = self.run_hostile("""
            def test_fails():
                assert False
        """)
        self.assertEqual(outcome, "failed")


if __name__ == "__main__":
    unittest.main()
