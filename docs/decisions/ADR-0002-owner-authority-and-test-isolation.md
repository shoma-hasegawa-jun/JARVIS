# ADR-0002: Owner authority and test isolation

- **Status:** Option B implemented and verified 2026-11-15 (owner decision: "Bで。必要な段階でAを導入する").
  Option A deferred until needed (before unattended operation, M7/M8).
- **Context:** Codex reported findings that code inside one OS account cannot fully close:
  - Review of `809624c`, P1-1: `owner_decide()` could be called without any owner evidence.
  - Review of `809624c`, P1-2: re-running acceptance tests executes test modules and `conftest.py`
    with the owner's full rights; argument checks and `shell=False` do not contain them.
  - Re-review of `79be47b`, P1: `transition()` could still set `accepted` without approval, and
    `git status` "clean" could hide modified files (`assume-unchanged` / `skip-worktree`), so the
    earlier claim "never runs code an agent changed" was **wrong**.

## What is implemented now

1. **Owner-final states need an approval bound to the exact decision.** `accepted` / `rejected`
   are authorized inside `HandoffLedger.transition()`, the only code path that writes them, so
   no public method skips the check. The approval digest covers the handoff, accept/reject, the
   envelope digest and the latest report digest; the approval id is written to the audit chain.
   No policy broker → decisions fail closed. The CLI asks for an interactive confirmation
   (typing the handoff-id prefix), refuses non-terminal stdin, then issues a 2-minute
   single-use approval.
2. **Unsandboxed verification runs a pinned snapshot, not the checkout.**
   `UnsandboxedTestVerifier` must be constructed with `owner_acknowledged_unsandboxed=True`.
   It materializes the commit recorded (and sealed in the audit chain) when the handoff was
   issued into a fresh temporary directory by reading git objects with
   `git --no-replace-objects cat-file --batch` and **recomputing every object's SHA-1** (commit,
   trees, blobs). Working-tree edits, untracked files, `assume-unchanged`/`skip-worktree`,
   replace refs and `info/attributes` therefore do not change what runs, and a tampered object
   store is refused. Python runs with `-I -B`. The ledger refuses it outright for handoffs that
   allowed `edit_repo`. A failover successor inherits the parent's recorded commit.

## What this does and does not guarantee

- **Guaranteed (within SHA-1 collision resistance):** the test and source *files* executed are
  exactly the regular files of the recorded commit. Symlink and submodule (gitlink) entries are
  **omitted**, not reproduced, so nothing is followed through them. A test that depends on them
  may fail, or may silently not be collected; a pass therefore says nothing about such tests.
- **Not guaranteed:** the *runtime*. The Python interpreter, `.venv` site-packages (including
  `.pth` files), the `git` binary and anything else outside the snapshot belong to the same OS
  user and can be modified by a same-user process. The snapshot is **not a sandbox**: the tests
  still run with the owner's file and network access.
- Any program running **as the same Windows user** can read the DPAPI-protected signing key,
  call the library directly and mint an approval, or edit the SQLite state. The measures above
  stop accidental and casual misuse and make forgery deliberate and auditable; they are **not**
  isolation from a same-user agent.
- With the host verifier alone, verifying **agent-modified** code is not safe; it stays refused
  for `edit_repo` handoffs. Since option B, agent-modified commits are verified only in the
  container (below).

## Option B as implemented (2026-11-15)

- `ContainerTestVerifier` (`src/jarvis/agents/sandbox.py`) runs the snapshot of a full commit id in
  a container: `--network none`, `--read-only` root, 256 MB `noexec` tmpfs, user 65534, `--cap-drop ALL`,
  `no-new-privileges`, PID/memory/CPU limits, read-only bind mount of the snapshot only, unique name
  and a forced stop on timeout. Missing Docker/engine/image → `refused`; **no host fallback**.
- Container output is untrusted: the host streams it through a fixed 8 KB tail buffer and stops the
  container after 4 MB (`failed`, "output limit exceeded"), so host memory stays bounded
  (Codex review 05fb06ba, P1). A forced stop runs `docker rm --force` (2 bounded attempts) and then
  confirms the container is gone; if that cannot be confirmed the result carries
  `cleanup="unknown"` with the container name, the CLI prints a warning and the verdict is never
  `verified` (Codex review 05fb06ba, P2).
- The verdict is decided on the fully drained output: over-limit output fails even when the
  container exits at once, and incomplete collection (reader error, no end of output, reader
  still running) fails closed. Removal is confirmed by container name after **every** run, not
  only after a forced stop, because a docker client exit does not prove the container stopped;
  `passed` also requires confirmed removal (Codex review 0d4923b2, P2).
- Handoff transition reasons (including cancellation reasons) are sealed in the audit chain;
  `decide` refuses when the chain does not verify or the event log differs from it
  (Codex review 0d4923b2, P2). This detects edits; it does not prevent a same-user process
  from rewriting the whole database (option A).
- Image: `python:3.13-slim@sha256:48d88481…` (linux/amd64, pinned by digest) plus 9 wheels pinned in
  `config/verifier-requirements.lock` (each SHA-256 cross-checked with PyPI), built by
  `jarvis.agents.sandbox_build build` with `docker build --network none`. The content-addressed image
  id is stored in `var/jarvis/state/sandbox.json` and re-checked before each run.
- The ledger allows container verification for `edit_repo` handoffs (unsandboxed stays refused).
  `ingest --verify-container --commit <sha>` verifies the agent's result commit after the owner
  reviewed its diff.
- **Verified for real** (`tests/security/test_sandbox_containment.py`, 6 tests against the engine):
  no network, read-only filesystem and no host mounts or Docker socket, uid/gid 65534 with zero
  effective capabilities and NoNewPrivs, PID and memory limits, timeout kill with no leftover
  container, failing tests reported as failed. Removing each hardening flag makes its test fail.
  A seventh test floods the host pipe and checks the cut-off and removal. Cleanup failure paths
  (`rm` failing, hanging, container still listed, engine unreachable) are covered with a stand-in
  docker CLI in `tests/unit/test_sandbox_unit.py`.
- **Evidence scope:** inside the Linux container 15 acceptance tests skip by design (Windows link
  tests, the git-dependent host verifier test). Container runs are therefore not evidence for
  Windows path, link or host-snapshot behaviour; those count only from host runs.

### Residual risks after B

- **Deferred hardening (Codex review 28ea4460, non-blocking):**
  - `timeout_s` bounds the test run only. Image probing, snapshot extraction (git object reads have
    no overall timeout) and cleanup (bounded retries, up to several minutes) are outside it; there is
    no end-to-end deadline yet.
  - A reader thread blocked on an inherited pipe makes the run fail after a 10-second join but is not
    terminated; repeated abnormal runs can retain daemon threads and handles.
  - Transition reasons written before reason sealing (`4390d79`) cannot be authenticated;
    `decide` reports how many are unverifiable.
  - An exit-0 client followed by a delayed forced removal can still pass when output is complete and
    removal is confirmed; this trusts the Docker client's exit status as the test outcome.

- Runtime gap for **container** verification is closed (interpreter and packages come from the
  pinned image). The host-side `UnsandboxedTestVerifier` keeps its documented runtime gap.
- Containers share the Docker Desktop VM kernel; a kernel or Docker escape is out of scope.
- Any same-user process can talk to the Docker engine and start an *unrestricted* container
  (e.g. one mounting `C:\`). Docker access is therefore owner-equivalent; this is part of the
  same-user problem that option A addresses.
- **Operational:** Docker Desktop must be started by the owner (Start menu), not from an agent shell.
  Agent shells of MSIX-packaged apps (Claude, Codex) run under AppData virtualization; Docker started
  from there leaves AF_UNIX socket files that nobody can open or remove (error 1920), which crashed
  Docker Desktop on 2026-11-15 (see openai/codex#52698, docker/desktop-feedback#460).

## Options for the owner

| Option | What it isolates | Cost / prerequisites |
|---|---|---|
| **A. Separate Windows standard account for coding agents** | Agents cannot read the owner's DPAPI key, JARVIS DB, `var/` or `.venv`; NTFS ACLs enforce it. Owner approvals stay in the owner account. | Create a local account, give it a repo checkout only. Account change → owner action. |
| **B. Container sandbox for verification (Docker, already installed)** | Snapshot runs with `--network none`, read-only mount, pinned image and its own interpreter, CPU/memory/time limits. Closes the runtime gap and allows verifying agent-modified code. | Start Docker Desktop and pull a pinned Python image (download → owner approval). |
| C. Windows Sandbox | Similar to B | Not available on Windows 11 **Home** (observed edition). |
| D. Keep current state | — | Do not use `--verify-unsandboxed` for edit handoffs (already enforced). |

**Recommendation:** B first (it closes the runtime gap, unblocks verified edit handoffs and is
reversible), then A before any unattended agent operation (M7/M8).
