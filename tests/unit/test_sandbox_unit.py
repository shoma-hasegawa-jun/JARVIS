"""Container verifier logic that can be checked without Docker.

These tests do NOT show that isolation works; the containment tests in
tests/security/test_sandbox_containment.py do, and they only count when they
actually run against a real Docker engine.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from jarvis.agents.sandbox import TAIL_BYTES, ContainerTestVerifier, docker_run_argv
from jarvis.agents.verify import VerificationResult

IMAGE = "sha256:" + "a" * 64
COMMIT = "b" * 40


class DockerArgvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.argv = docker_run_argv(docker="docker", name="n", image_id=IMAGE, snapshot=Path("C:/snap"),
                                    args=["tests/x.py", "-q"])

    def pair(self, flag: str) -> str:
        return self.argv[self.argv.index(flag) + 1]

    def test_hardening_flags_present(self) -> None:
        self.assertEqual(self.pair("--network"), "none")
        self.assertIn("--read-only", self.argv)
        self.assertEqual(self.pair("--user"), "65534:65534")
        self.assertEqual(self.pair("--cap-drop"), "ALL")
        self.assertEqual(self.pair("--security-opt"), "no-new-privileges")
        self.assertIn("readonly", self.pair("--mount"))
        self.assertEqual(self.pair("--memory"), self.pair("--memory-swap"))
        self.assertNotIn("--privileged", self.argv)
        self.assertFalse(any(a.startswith("-v") or a == "--volume" for a in self.argv), "only the snapshot mount")

    def test_image_and_command_position(self) -> None:
        i = self.argv.index(IMAGE)
        self.assertEqual(self.argv[i + 1:], ["-I", "-B", "-m", "pytest", "-p", "no:cacheprovider",
                                             "tests/x.py", "-q"])

    def test_unpinned_images_rejected(self) -> None:
        for bad in ["python:3.13-slim", "python@sha256:" + "a" * 64, "sha256:short", "--privileged"]:
            with self.subTest(image=bad), self.assertRaises(ValueError):
                docker_run_argv(docker="docker", name="n", image_id=bad, snapshot=Path("C:/s"), args=["tests"])


class NoHostFallbackTests(unittest.TestCase):
    def test_missing_docker_refuses_without_running_anything(self) -> None:
        v = ContainerTestVerifier(Path("."), commit=COMMIT, image_id=IMAGE, docker="definitely-not-docker-xyz")
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("must not execute")):
            result = v.verify("pytest tests/unit -q")
        self.assertEqual(result.outcome, "refused")
        self.assertIn("docker CLI not found", result.tail)

    def test_engine_down_refuses(self) -> None:
        v = ContainerTestVerifier(Path("."), commit=COMMIT, image_id=IMAGE)
        down = subprocess.CompletedProcess(["docker"], 1, "", "cannot connect")
        calls: list[list[str]] = []

        def fake_run(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
            calls.append(argv)
            return down

        with mock.patch("shutil.which", return_value="docker"), mock.patch.object(subprocess, "run", fake_run):
            result = v.verify("pytest tests/unit -q")
        self.assertEqual(result.outcome, "refused")
        self.assertEqual(len(calls), 1, "only the availability probe ran")
        self.assertEqual(calls[0][:3], ["docker", "image", "inspect"])

    def test_invalid_inputs_refused_or_unsupported(self) -> None:
        self.assertEqual(ContainerTestVerifier(Path("."), commit=None, image_id=IMAGE)
                         .verify("pytest tests -q").outcome, "refused")
        self.assertEqual(ContainerTestVerifier(Path("."), commit=COMMIT, image_id="python:latest")
                         .verify("pytest tests -q").outcome, "refused")
        self.assertEqual(ContainerTestVerifier(Path("."), commit=COMMIT, image_id=IMAGE)
                         .verify("python -c 1").outcome, "unsupported")

    def test_isolation_label(self) -> None:
        self.assertEqual(ContainerTestVerifier.isolation, "container")


REAL_POPEN = subprocess.Popen
FLOOD = "import sys\nb = b'x' * 65536 + b'\\n'\nwhile True:\n    sys.stdout.buffer.write(b)\n"
HANG = "import time; time.sleep(120)"


class FakeDocker:
    """Stands in for the docker CLI: `docker run` becomes a real child process running `script`;
    `rm --force` / `ps` answer as configured. Nothing here talks to Docker."""

    def __init__(self, script: str, *, rm: object = 0, gone: bool = True) -> None:
        self.script = script
        self.rm = rm  # int return code, or an exception instance to raise
        self.gone = gone
        self.calls: list[list[str]] = []
        self.children: list[subprocess.Popen[bytes]] = []

    def popen(self, argv: list[str], **kw: Any) -> subprocess.Popen[bytes]:
        self.calls.append(argv)
        child = REAL_POPEN([sys.executable, "-c", self.script], **kw)
        self.children.append(child)
        return child

    def run(self, argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        if argv[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(argv, 0, IMAGE + "\n", "")
        if argv[1:3] == ["rm", "--force"]:
            if isinstance(self.rm, BaseException):
                raise self.rm
            if self.rm == 0:
                for c in self.children:  # a successful rm -f ends the container, so the client exits
                    c.kill()
            return subprocess.CompletedProcess(argv, int(self.rm), "", "")  # type: ignore[call-overload]
        if argv[1:3] == ["ps", "--all"]:
            return subprocess.CompletedProcess(argv, 0, "" if self.gone else "abc123\n", "")
        raise AssertionError(f"unexpected docker call {argv}")

    def verify(self, **kw: Any) -> VerificationResult:
        v = ContainerTestVerifier(Path("."), commit=COMMIT, image_id=IMAGE, **kw)
        with mock.patch("shutil.which", return_value="docker"), \
                mock.patch("jarvis.agents.sandbox.export_commit"), \
                mock.patch.object(subprocess, "run", self.run), \
                mock.patch.object(subprocess, "Popen", self.popen):
            try:
                return v.verify("pytest tests/unit -q")
            finally:
                for c in self.children:
                    if c.poll() is None:
                        c.kill()
                        c.wait()

    def did(self, verb: str) -> int:
        return sum(1 for a in self.calls if a[1:2] == [verb])


class OutputBoundTests(unittest.TestCase):
    """[Codex P1, review 05fb06ba] untrusted container output must not grow host memory without bound."""

    def test_flooding_output_is_cut_off_and_container_removed(self) -> None:
        docker = FakeDocker(FLOOD)
        with mock.patch("jarvis.agents.sandbox._BoundedSink.start", autospec=True,
                        side_effect=_sink_start_spy) as start:
            result = docker.verify(max_output_bytes=2 * 1024 * 1024, timeout_s=60)
        sink = start.call_args.args[0]
        self.assertEqual(result.outcome, "failed")
        self.assertIn("output limit exceeded", result.tail)
        self.assertEqual(result.cleanup, "ok")
        self.assertGreater(sink.total, 2 * 1024 * 1024, "the flood really exceeded the limit")
        self.assertLessEqual(len(sink.tail), TAIL_BYTES, "host keeps only a fixed-size tail")
        self.assertGreaterEqual(docker.did("rm"), 1)

    def test_normal_output_is_not_affected(self) -> None:
        docker = FakeDocker("print('1 passed in 0.01s')")
        result = docker.verify()
        self.assertEqual((result.outcome, result.exit_code, result.cleanup), ("passed", 0, "ok"))
        self.assertIn("1 passed", result.tail)
        self.assertEqual(docker.did("rm"), 0, "a container that exited by itself is removed by --rm")
        self.assertGreaterEqual(docker.did("ps"), 1, "removal is confirmed even after a normal exit")

    def test_over_limit_output_that_exits_quickly_does_not_pass(self) -> None:
        # [Codex P2, review 0d4923b2] the exit used to be seen before the overflow flag
        docker = FakeDocker("import sys; sys.stdout.buffer.write(b'x' * 65536); sys.stdout.flush()")
        result = docker.verify(max_output_bytes=1024)
        self.assertEqual(result.outcome, "failed")
        self.assertIn("output limit exceeded", result.tail)

    def test_incomplete_output_collection_does_not_pass(self) -> None:
        def broken_reader(self: Any) -> None:
            self.error = "OSError"

        docker = FakeDocker("print('1 passed')")
        with mock.patch("jarvis.agents.sandbox._BoundedSink.run", broken_reader):
            result = docker.verify()
        self.assertEqual(result.outcome, "failed")
        self.assertIn("output collection incomplete", result.tail)


def _sink_start_spy(self: Any) -> None:
    threading.Thread.start(self)


class CleanupFailureTests(unittest.TestCase):
    """[Codex P2, review 05fb06ba] a failed or hung forced stop must be reported, not swallowed."""

    def test_timeout_with_confirmed_removal(self) -> None:
        docker = FakeDocker(HANG)
        result = docker.verify(timeout_s=0.5)
        self.assertEqual((result.outcome, result.cleanup), ("timeout", "ok"))

    def test_rm_failure_reports_cleanup_unknown(self) -> None:
        docker = FakeDocker(HANG, rm=1, gone=False)
        result = docker.verify(timeout_s=0.5)
        self.assertEqual((result.outcome, result.cleanup), ("timeout", "unknown"))
        self.assertIn("CLEANUP UNKNOWN", result.tail)
        self.assertIn("docker rm -f jarvis-verify-", result.tail)
        self.assertEqual(docker.did("rm"), 2, "bounded retries, then give up")

    def test_rm_hanging_does_not_raise(self) -> None:
        docker = FakeDocker(HANG, rm=subprocess.TimeoutExpired(["docker", "rm"], 60), gone=False)
        result = docker.verify(timeout_s=0.5)
        self.assertEqual((result.outcome, result.cleanup), ("timeout", "unknown"))

    def test_rm_ok_but_container_still_listed_is_unknown(self) -> None:
        docker = FakeDocker(HANG, rm=0, gone=False)
        result = docker.verify(timeout_s=0.5)
        self.assertEqual(result.cleanup, "unknown", "removal must be confirmed, not assumed")

    def test_abnormal_client_exit_reconciles_by_name(self) -> None:
        # [Codex P2, review 0d4923b2] a failed/disconnected client does not prove the container stopped
        docker = FakeDocker("import sys; sys.exit(1)", rm=1, gone=False)
        result = docker.verify()
        self.assertEqual((result.outcome, result.cleanup), ("failed", "unknown"))
        self.assertIn("CLEANUP UNKNOWN", result.tail)
        self.assertEqual(docker.did("rm"), 2, "forced removal attempted after the client exited")

    def test_client_exit_zero_with_container_left_is_not_passed(self) -> None:
        docker = FakeDocker("print('1 passed')", rm=1, gone=False)
        result = docker.verify()
        self.assertEqual((result.outcome, result.cleanup), ("failed", "unknown"))

    def test_lagging_rm_removal_is_waited_for(self) -> None:
        docker = FakeDocker("print('1 passed')")
        answers = iter(["abc123\n", ""])
        original = docker.run

        def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            if argv[1:3] == ["ps", "--all"]:
                docker.calls.append(argv)
                return subprocess.CompletedProcess(argv, 0, next(answers, ""), "")
            return original(argv, **kw)

        docker.run = run  # type: ignore[method-assign]
        result = docker.verify()
        self.assertEqual((result.outcome, result.cleanup), ("passed", "ok"))
        self.assertEqual(docker.did("rm"), 0)

    def test_ps_unavailable_is_unknown(self) -> None:
        docker = FakeDocker(HANG, rm=1, gone=False)
        original = docker.run

        def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            if argv[1:3] == ["ps", "--all"]:
                raise OSError("engine gone")
            return original(argv, **kw)

        docker.run = run  # type: ignore[method-assign]
        result = docker.verify(timeout_s=0.5)
        self.assertEqual(result.cleanup, "unknown")


if __name__ == "__main__":
    unittest.main()
