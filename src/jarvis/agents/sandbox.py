"""Container sandbox for re-running acceptance tests (ADR-0002 option B).

`ContainerTestVerifier` runs the envelope's pytest command inside a Docker
container built from a digest-pinned base image plus hash-locked wheels. The
code under test is a hash-verified snapshot of one git commit (`gitsnap`),
mounted read-only. The container has:

- no network (`--network none`), read-only root filesystem, a small tmpfs;
- an unprivileged user (65534), all capabilities dropped, no-new-privileges;
- memory, CPU, PID and wall-clock limits; a unique name so it can be killed.

Container output is untrusted and unbounded, so the host streams it through a
fixed-size tail buffer and stops the container once a byte limit is exceeded.
After a forced stop the container's removal is confirmed; if it cannot be
confirmed the result says `cleanup="unknown"` instead of pretending.

If Docker, the image or the snapshot is unavailable the result is `refused`.
There is deliberately **no fallback** to running tests on the host.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import IO

from jarvis.agents.gitsnap import SHA1_RE, SnapshotError, export_commit
from jarvis.agents.verify import PYTEST_PREFIX, VerificationResult, pytest_args

BASE_IMAGE = ("python:3.13-slim@sha256:"
              "48d884813cf44e927cf64c5529dd630dd3b18338c6dc727991eef9b71e934a20")  # linux/amd64, pinned
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
CONTAINER_WORKDIR = "/work"
MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # pytest -q output of the acceptance suites is a few KB
TAIL_BYTES = 8192
_CHUNK = 65536
_CLEANUP_ATTEMPTS = 2
_DOCKER_CALL_TIMEOUT_S = 60
_GONE_POLLS = 5
_GONE_POLL_S = 0.5


class _BoundedSink(threading.Thread):
    """Drains a pipe, keeping only the last `TAIL_BYTES`; flags when `limit` bytes were exceeded.

    It keeps draining (and discarding) after overflow so the producer never blocks on a full pipe.
    Host memory use is bounded by `TAIL_BYTES + _CHUNK` regardless of how much the container writes.
    """

    def __init__(self, stream: IO[bytes], limit: int) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.limit = limit
        self.total = 0
        self.tail = b""
        self.overflow = threading.Event()
        self.eof = threading.Event()  # set only when the pipe was read to its end without error
        self.error: str | None = None

    def run(self) -> None:
        try:
            fd = self.stream.fileno()
            while chunk := os.read(fd, _CHUNK):  # returns what is available, at most _CHUNK bytes
                self.total += len(chunk)
                self.tail = (self.tail + chunk)[-TAIL_BYTES:]
                if self.total > self.limit:
                    self.overflow.set()
            self.eof.set()
        except (OSError, ValueError) as exc:
            self.error = type(exc).__name__  # output incomplete: the caller must not grant "passed"


def _tail_text(raw: bytes) -> str:
    return "\n".join(raw.decode("utf-8", errors="replace").strip().splitlines()[-3:])[:500]


def docker_run_argv(*, docker: str, name: str, image_id: str, snapshot: Path, args: list[str],
                    memory: str = "1g", cpus: str = "2", pids: int = 256) -> list[str]:
    """The exact `docker run` invocation. Kept pure so its flags can be tested without Docker."""
    if not IMAGE_ID_RE.match(image_id):
        raise ValueError("image must be a local content-addressed id (sha256:<64 hex>)")
    return [
        docker, "run", "--rm", "--name", name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=256m",
        "--user", "65534:65534",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", str(pids),
        "--memory", memory, "--memory-swap", memory,
        "--cpus", cpus,
        "--mount", f"type=bind,source={snapshot},target={CONTAINER_WORKDIR},readonly",
        "--workdir", CONTAINER_WORKDIR,
        "--env", "HOME=/tmp", "--env", "TMPDIR=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--entrypoint", "python",
        image_id,
        *PYTEST_PREFIX, *args,
    ]


class ContainerTestVerifier:
    isolation = "container"

    def __init__(self, repo_root: Path, *, commit: str | None, image_id: str, docker: str = "docker",
                 timeout_s: float = 600.0, max_output_bytes: int = MAX_OUTPUT_BYTES) -> None:
        self.repo_root = repo_root
        self.commit = commit
        self.image_id = image_id
        self.docker = docker
        self.timeout_s = timeout_s
        self.max_output_bytes = max_output_bytes

    def _refused(self, command: str, why: str) -> VerificationResult:
        return VerificationResult(command, "refused", None, why)

    def _docker_ok(self) -> str | None:
        if shutil.which(self.docker) is None:
            return "docker CLI not found"
        try:
            proc = subprocess.run([self.docker, "image", "inspect", "--format", "{{.Id}}", self.image_id],
                                  capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"docker unavailable: {type(exc).__name__}"
        if proc.returncode != 0:
            return "docker engine unavailable or verifier image not present"
        if proc.stdout.strip() != self.image_id:
            return "verifier image id mismatch"
        return None

    def verify(self, command: str) -> VerificationResult:
        try:
            args = pytest_args(command)
        except ValueError as exc:
            return VerificationResult(command, "unsupported", None, str(exc))
        if not self.commit or not SHA1_RE.match(self.commit):
            return self._refused(command, "no full commit id to verify")
        if not IMAGE_ID_RE.match(self.image_id):
            return self._refused(command, "verifier image is not pinned by content id")
        problem = self._docker_ok()
        if problem:
            return self._refused(command, problem)  # never fall back to the host
        snapshot = Path(tempfile.mkdtemp(prefix="jarvis-sandbox-"))
        name = f"jarvis-verify-{uuid.uuid4().hex[:12]}"
        try:
            try:
                export_commit(self.repo_root, self.commit, snapshot)
            except SnapshotError as exc:
                return self._refused(command, f"snapshot failed: {exc}")
            argv = docker_run_argv(docker=self.docker, name=name, image_id=self.image_id,
                                   snapshot=snapshot, args=args)
            return self._run(command, argv, name)
        finally:
            shutil.rmtree(snapshot, ignore_errors=True)

    def _run(self, command: str, argv: list[str], name: str) -> VerificationResult:
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
        except OSError as exc:
            return self._refused(command, f"docker could not be started: {type(exc).__name__}")
        assert proc.stdout is not None
        sink = _BoundedSink(proc.stdout, self.max_output_bytes)
        sink.start()
        deadline = time.monotonic() + self.timeout_s
        stop_reason: str | None = None
        returncode: int | None = None
        try:
            while True:
                try:
                    returncode = proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if sink.overflow.is_set():
                    stop_reason = "output_limit"
                    break
                if time.monotonic() >= deadline:
                    stop_reason = "timeout"
                    break
        finally:
            # Also reached on an unexpected exception (e.g. KeyboardInterrupt): never leave it running.
            # Whatever the docker client reported, its exit does not prove the container is gone
            # (Codex review 0d4923b2, P2), so removal is always confirmed by name.
            if returncode is None:
                cleanup = self._force_remove(name)
                self._reap(proc)
            else:
                cleanup = "ok" if self._gone_after_exit(name) else self._force_remove(name)
            sink.join(timeout=10)
        # Decide on the fully drained output, not on the state seen inside the wait loop:
        # a run that exceeded the limit and exited quickly must not pass (Codex review 0d4923b2, P2).
        if sink.overflow.is_set():
            stop_reason = stop_reason or "output_limit"
        complete = sink.eof.is_set() and not sink.is_alive() and sink.error is None
        tail = _tail_text(sink.tail)
        if cleanup == "unknown":
            tail = (f"CLEANUP UNKNOWN: container {name} may still be running; check `docker ps -a` "
                    f"and remove it with `docker rm -f {name}`\n{tail}")
        if stop_reason == "timeout":
            return VerificationResult(command, "timeout", None, tail, cleanup)
        if stop_reason == "output_limit":
            return VerificationResult(command, "failed", None,
                                      f"output limit exceeded ({self.max_output_bytes} bytes); container stopped\n"
                                      f"{tail}", cleanup)
        if not complete:
            why = sink.error or ("reader still running" if sink.is_alive() else "no end of output")
            return VerificationResult(command, "failed", returncode,
                                      f"output collection incomplete ({why}); not treated as passed\n{tail}", cleanup)
        if returncode == 125:  # docker itself failed to start the container
            return VerificationResult(command, "refused", None, f"container failed to start: {tail}", cleanup)
        outcome = "passed" if returncode == 0 and cleanup == "ok" else "failed"
        return VerificationResult(command, outcome, returncode, tail, cleanup)

    def _gone_after_exit(self, name: str) -> bool:
        """`--rm` removal can lag the client's exit slightly; poll briefly before forcing."""
        for _ in range(_GONE_POLLS):
            if self._confirmed_gone(name):
                return True
            time.sleep(_GONE_POLL_S)
        return False

    def _force_remove(self, name: str) -> str:
        """Kill and remove the container, then confirm it is gone. Returns "ok" or "unknown"."""
        for _ in range(_CLEANUP_ATTEMPTS):
            try:
                subprocess.run([self.docker, "rm", "--force", name], capture_output=True,
                               timeout=_DOCKER_CALL_TIMEOUT_S, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if self._confirmed_gone(name):
                return "ok"
        return "unknown"

    def _confirmed_gone(self, name: str) -> bool:
        try:
            proc = subprocess.run([self.docker, "ps", "--all", "--quiet", "--filter", f"name=^/{name}$"],
                                  capture_output=True, text=True, timeout=_DOCKER_CALL_TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return proc.returncode == 0 and proc.stdout.strip() == ""

    @staticmethod
    def _reap(proc: subprocess.Popen[bytes]) -> None:
        """Stop the local docker CLI client (the container itself is handled by `_force_remove`)."""
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
