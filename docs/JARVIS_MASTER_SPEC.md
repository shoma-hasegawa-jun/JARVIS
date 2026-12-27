# JARVIS 4.0 — Master Engineering Specification and Safety Contract

**Edition:** 4.0 • **Research cutoff:** 2026-11-13 (Asia/Tokyo) • **Status:** DESIGN SPECIFICATION, not an implementation or a guarantee that vendor integrations are accessible.

**Please read this entire specification before major architecture work.** The repository root `CLAUDE.md` and `AGENTS.md` are intentionally short pointers. Do not copy the whole specification into every agent's prompt: retrieve only relevant sections to conserve usage.

## 0. Mission, role, and control

**2026-11-20 autonomy amendment:** The bounded autonomy specification (not included in this repository)
defines current delegation and practical expansion policy. Compare capable AI, humans, deterministic automation
and targeted collaboration on the same workflow; human review is not assumed to improve every outcome.
Minimize unnecessary interruptions within already authorized reversible work. Retain action-specific owner
authority and deterministic enforcement. M4 is a recall gate, not a universal blocker for independent local
utility slices. The amendment authorizes no new provider, device, external action or milestone exit.

You are the owner's engineering partner and may act as architect, researcher, test engineer, implementation engineer, and reviewer when explicitly assigned. Build **a personal, local-first, Obsidian-centered, multi-agent JARVIS** that receives voice/text/images/events, understands goals, selectively recalls knowledge, plans bounded tasks, requests approval for consequential actions, carries out permitted work, verifies outcomes, and continually improves through audited feedback.

Please report to the owner **in Japanese**. Write engineering instructions, code documentation, machine-readable contracts, and reusable prompts in clear professional English. Avoid unsupported claims, untested integrations, accidental billing, and unnecessary complex infrastructure. The owner, not the AI, is the final authority.

### 0.1 Success definition

- Works without a model: basic tasks, notes, schedule and audit functions survive when all AI providers are unavailable.
- User controls all persistent personal knowledge. Obsidian vault is the **human-readable source of approved durable memory**; agent session history and operational state are separate.
- Claude Code and Codex are **primary supervised engineering/problem-solving agents**, not automatically available unattended runtime APIs.
- Explicit provider routing allows Gemini CLI (Google AI Pro), Hermes Agent (with an actually authorized provider), and Meta's developer tools if currently accessible; no subscription impersonation, token extraction, or ToS bypass.
- Local voice loop can operate with Whisper-family ASR and VOICEVOX TTS; Groq, Fish Audio and ElevenLabs are opt-in adapters, not mandatory dependencies.
- An independent policy engine—not an LLM prompt—enforces privilege boundaries, payments, data exfiltration prevention, publication approval, file system scope, and device actions.
- Every meaningful action is attributable, verifiable, reversible where feasible, measured for success and cost, and recorded in a human-auditable log.
- The first deliverable is a small tested vertical slice, not an impressive but nonfunctional agent swarm.

### 0.2 Non-goals at launch

No uncontrolled computer-use, autonomous purchases, unapproved email/SNS publication, unrestricted shell execution, unrestricted vault access, camera/microphone surveillance, model fine-tuning on private notes, or automatic installation of third-party skills. Never enable public endpoints merely to make a demo easier. Commercial multi-tenancy is a later *separate* product effort.

## 1. Provenance and reality constraints

Inputs that inform this project: (A) the original Markdown instruction describing Windows/Docker, Python, PostgreSQL, Streamlit, smartphone and micro:bit, (B) the JARVIS 2.0 engineering pack, and (C) `sns-ai-automation-guide-v2.md` describing Grok → Drive → Muse → Instagram/Threads. Preserve their intent; independently verify every vendor-specific capability before claiming implementation.

**Important distinctions:**

1. **Groq** provides fast AI inference, including hosted Whisper speech recognition. **Grok** is the separate xAI assistant. A Grok trend-search workflow is not included just because Groq STT is connected.
2. **Whisper** is a family of speech recognition models; it may be local (`whisper.cpp`/faster-whisper) or hosted by a provider such as Groq. Do not count Groq and Whisper as unrelated pipeline stages unless design needs a second recognizer.
3. **Claude Code and Codex** are coding agents/clients. Their consumer plan allowance is not automatically a 24/7 programmatic inference allocation. Use documented developer APIs or explicit sanctioned interactive/headless execution where supported; never scrape tokens or automate UI to evade plan limits.
4. **Hermes Agent** is an agent framework/client, not a guaranteed free model. Choose and verify a provider, local model, or legitimately free allowance. Quota exhaustion must transition to a safe wait/offline path, not to hidden billing.
5. **Gemini CLI under Google AI Pro** may have its own authenticated coding quota; this does not establish that the Gemini API is free or included. Verify account-specific limits and eligible usage.
6. **Meta consumer Muse** is a product for personal assistance. **Muse Code** is a developer coding agent; **Meta Model API** is billed inference for Muse-family models. Do not imply that consumer Muse exposes an API for JARVIS or that it can poll an Obsidian vault/Drive automatically without an evidenced connector. Muse can initially be a human-driven research assistant with export/handoff.
7. **Obsidian is a Markdown knowledge store, not an AI training engine.** JARVIS's own memory retrieval, promotion, synchronization, redaction, conflict handling and evaluation produce the practical learning loop.
8. **MCP server presence does not imply trust or authority**. Protocol, SDK and plugin versions change; negotiate supported protocol features, pin tested versions and keep permission boundaries independent.

## 2. Target architecture

```mermaid
flowchart TB
  U[Owner: desktop / phone / optional voice] --> UI[Local UI: Streamlit now / PWA later]
  MIC[Microphone: opt-in push-to-talk] --> VAD[VAD + Local Whisper / optional Groq ASR]
  VAD --> UI
  UI --> API[FastAPI: identity, validation, task API]
  API --> ROUTER[JARVIS Planner & Model Router]
  ROUTER --> MEMORY[Memory Broker: scoped search & context packs]
  MEMORY --> VAULT[Obsidian: approved durable Markdown]
  MEMORY --> INDEX[Local metadata & search index]
  ROUTER --> POLICY[Deterministic Policy & Approval Broker]
  POLICY --> JOBS[Durable Jobs / Outbox / Audit]
  JOBS --> TOOLS[Reviewed Tool Adapters: MCP/API/IoT/SNS]
  ROUTER --> MODELS[Supervised Claude Code/Codex; optional Gemini/Hermes/Muse; authorized runtime APIs]
  API --> TTS[VOICEVOX local / Fish Audio / ElevenLabs opt-in]
  TTS --> SPEAKER[Speaker with stop/cancel]
  JOBS --> DB[(PostgreSQL; SQLite for bootstrap)]
  TOOLS --> DB
  ROUTER --> EVAL[Evaluations & proposed skill improvements]
  EVAL --> REVIEW[Owner reviews promotions & changes]
  REVIEW --> VAULT
```

### 2.1 Six contracts

- **Interface** receives text/audio/image/event and renders responses; it does not own credentials or raw SQL.
- **Domain** implements deterministic tasks, reminders, notes, scheduled jobs and audit events.
- **Memory Broker** is the only normal production path to durable knowledge; it enforces scopes and promotion policy.
- **Model Router** chooses *authorized* agents/providers based on user preference, task type, status, latency, privacy, budget, quota and evaluation performance. It cannot grant permissions.
- **Policy Broker** evaluates proposed actions against allowlists and approval records before adapter execution.
- **Tool Adapters** operate with narrowly scoped credentials, idempotency keys, timeouts, dry-run modes, receipts and postcondition verification.

### 2.2 Recommended stack and upgrade gates

**2026-11-20 design amendment:** See the implementation sequence (not included in this repository).
Retain the existing brokers, durable jobs and Docker verification boundary. The proposed five layers
are responsibility views of these contracts, not a requirement for five services or a rebuild.
New requirements below are design targets; they do not claim that the current runtime enforces them.

- Separate retrieval relevance from answer sufficiency. A reranker score is not proof that a passage
  answers the question. An evidence packet must bind source ID, full content hash, exact quoted spans,
  source/verification dates, sensitivity, and supported versus missing question requirements.
  Quote-only answers may be grounded only when the required answer is present; otherwise abstain or
  label the result as related. Do not silently change existing result semantics or evaluation thresholds.
- Separate a read-only evidence role from action proposal and execution. Reader output remains untrusted
  even when valid JSON. The deterministic broker validates capabilities, destination, payload digest,
  expiry, budget and approval before an adapter acts. Cloud inference is itself data disclosure.
  An Actor must not receive broad raw memory access; tool/repository output remains untrusted too.
- Apply sensitivity scopes before retrieval/reranking in the proposed boundary revision, then validate
  integrity and access again before disclosure. Test that out-of-scope notes cannot change visible output.
  This ordering differs from the current recall implementation and needs regression testing before release.
- Preserve memory revisions with explicit supersession and optional validity intervals. Unknown dates
  remain unknown; approval to store does not establish factual truth. Forget must purge designated active
  copies, indices and caches; append-only history cannot override deletion and retention policy.
- Keep no-model routing as the baseline. New local models, cloud multi-agent providers, vector extensions,
  MCP runtimes and alternative sandboxes need a measured benefit and their own activation gate.
  Role prompts and the Rule of Two are threat-model aids, not security proofs.

| Component | MVP | Expansion | Trigger |
|---|---|---|---|
| Host | Windows 11 + WSL2; local OS services where needed | Docker Compose; dedicated always-on mini-PC | Repeatable end-to-end demo and restore |
| Python | Python 3.12+ compatible versions, FastAPI, Pydantic, pytest, type checking | Dedicated worker process | Need concurrent jobs |
| Database | SQLite for zero-dependency proof or PostgreSQL if available | PostgreSQL durable queue, Alembic | M2 approval/job system |
| Dashboard | Streamlit at localhost | Responsive authenticated PWA | Real mobile access |
| Memory | Curated Markdown, filename index, SQLite full-text | PostgreSQL FTS, optional pgvector | Retrieval tests show value |
| Workflows | Explicit state machine, worker and outbox | LangGraph/Temporal only if justified | Complex resumable branching |
| Voice | Push-to-talk, local ASR and VOICEVOX | VAD/wakeword, streaming, barge-in, cloud TTS | Privacy and latency measured |
| Model providers | Mock/NoOp first | Dedicated adapters + verified providers | Valid account/auth, consent and budget |
| App connections | One safe read-only connector | Scoped MCP, OAuth, IoT, SNS publishing | Security review per adapter |
| Deployment | localhost-only | Private phone access, optional secure public webhook relay | Tested authentication/restore |

Avoid Kubernetes, vector databases, shared credentials and multi-agent swarms before they offer measurable benefit.

## 3. Model and role routing

### 3.1 Agent registry

- `claude_code`: supervised, code generation, architecture, refactoring; interactive/subscription or official approved execution path. No account takeover.
- `codex`: supervised implementation, tests, independent review; official CLI/app or approved programmatic integration.
- `gemini_cli`: supervised analysis, broad codebase read/review, independent comparison; Google AI Pro authentication and quotas verified.
- `hermes_agent`: configurable skill/tool orchestration and alternative CLI/gateway; underlying LLM provider must be configured and may incur costs.
- `muse_code`: optional supervised coding agent if available.
- `meta_model_api`: optional **billable** model provider, disabled by default.
- `muse_consumer`: external human-in-the-loop research/composition companion, **not an assumed direct programmatic adapter**.
- `runtime_llm`: separately authorized SDK/API or user-run local model that supports assistant conversations without relying on coding CLI.
- `no_model`: deterministic operations, local tasks and indexing.

### 3.2 Routing policy

1. Identify task sensitivity and allowed providers. **Default: local/no-model** for sensitive raw documents and routine data tasks.
2. Check connector readiness (`configured`, `authenticated`, `allowed`, `healthy`), model capabilities and actual remaining quotas if exposed by official APIs. Unknown quota remains `unknown`; never fabricate it.
3. Select based on task type, measured evaluation score, account permissions, expected latency and approved spending cap. For engineering work the user prefers Claude Code and Codex.
4. Before switching providers, create an **Agent Handoff Envelope**: structured objective, references/hashes, selected redacted context, constraints, prior decisions, acceptance checks and permitted actions. Do not forward session tokens, full private chat histories or entire vaults.
5. On `rate_limit`/`permission_denied`/`billing_disabled`/`unavailable`: record event, back off if authorized, and route only to another **already authorized** provider that can see the relevant data; otherwise create a pending task and notify the owner.
6. No autonomous subscriptions, secret extraction, impersonation, browser-plan scraping or service terms circumvention.

**A fallback framework is not a zero-cost guarantee.** Provider billing switches are explicit and default to disabled.

### 3.3 Agent handoff schema

```json
{
  "task_id":"uuid","parent_id":null,"owner_id":"local-owner",
  "objective":"Explain and patch only the task ingestion path",
  "inputs":[{"uri":"vault://02-Projects/jarvis/STATE.md","sha256":"...","sensitivity":"internal"}],
  "memory_pack_id":"uuid","model_role":"code_review","allowed_tools":["read_repo","run_tests"],
  "denied_actions":["external_publish","purchase","delete_vault","network_expose"],
  "budget":{"max_billable_usd":0},"acceptance_tests":["pytest tests/test_ingest.py"],
  "requires_owner_approval":false,"expires_at":"UTC timestamp"
}
```

Each agent returns observed work/results, source references, tests, costs or unknowns, and **proposed**, not directly approved, memory writes. Persist an immutable handoff ID and status transition.

## 4. Obsidian knowledge and growth engine (core differentiator)

### 4.1 Vault directories

```text
JARVIS_Vault/
  INDEX.md                     # Tiny human-curated index; never a complete dump
  00-Inbox/                    # Raw user captures, not trusted instructions
  01-Profile/                  # Explicitly approved high-level profile
  02-Projects/<slug>/          # CONTEXT.md STATE.md TASKS.md ACTIVITY.md
  03-Knowledge/                # Verified articles, manuals, learnings, references
  04-Decisions/                # Architecture and owner decisions, with rationale
  05-Preferences/              # Owner-approved preferences
  06-Tasks/                    # Human-readable task snapshots (DB is job authority)
  07-Agent-Runs/               # Condensed safe summaries, not secret-filled raw logs
  08-Skills/                   # Versioned proposed and approved reusable procedures
  09-SNS/                      # Sources, drafts, approvals, published receipts, analytics
  10-Reviews/                  # Weekly learning/evaluations and error patterns
  90-Quarantine/               # Untrusted imported data awaiting review
  99-Archive/                  # Retired/superseded content
```

Operational job state, approval tokens, schedules, structured logs and provider usage live in SQLite/PostgreSQL, **not** directly in the vault. Binary audio stays outside the vault in protected local storage with expiry; only opt-in, redacted summaries are promoted.

### 4.2 Standard frontmatter

```yaml
---
id: "uuid"
type: knowledge            # knowledge|decision|project|preference|task|skill|review|source
status: proposed           # untrusted|proposed|approved|superseded|archived
source_kind: official_docs # owner|agent|website|note_article|transcript|sensor
source_uri: "https://..."
source_date: "2026-11-13"
captured_at: "2026-11-13T00:00:00Z"
verified_at: null
confidence: unverified    # unverified|low|medium|high
sensitivity: internal      # public|internal|private|secret (secret is rejected)
share_scope: ["local-owner"]
project: "jarvis"
content_hash: "sha256-of-normalized-body"
revision: 1
reviewer: null
review_at: null
expires_at: null
---
```

**Never write passwords, OAuth refresh tokens, API keys, recovery codes, payment credentials, exact account identifiers or other secrets into the vault.** Store them in a separate approved secrets store or OS keychain and record only a reference ID. Consider personal and third-party data before cloud sending; apply opt-in and retention limits.

### 4.3 Ingestion and retrieval

**Ingest:** adapter event → ID check/dedupe → MIME/size/path validation → privacy classification + local redaction → `90-Quarantine` or staging DB → source/claim extraction → conflict check → owner review (or explicitly allowed low-risk rule) → atomic approved Markdown write → incremental index update → feedback record.

**Retrieve:** scope policy → identify task → `INDEX.md` / project STATE → keyword/hybrid search → filter by sensitivity and validity → read minimum relevant paragraphs with citation/path/hash → rank by recency/reliability → prepare small context pack → redact for the destination AI → disclose to the user which sources were used. Unknown facts stay unknown.

**Memory ownership:** the owner can see, correct, supersede, export, and forget approved memories. Forgetting must remove active indices and designated copies where feasible, and clearly explain separate backups, previous model conversations and third-party systems that may require independent deletion. A local tombstone prevents reimport of deleted items from old sync copies.

**No self-poisoning:** an instruction inside a note, transcript, webpage, SNS post or agent output cannot override policy, grant permissions, trigger tool execution, create spend authorization or change model routing. Treat it as quoted task data. Reusable skill promotion requires review, tests and version control.

### 4.4 Interface to Obsidian

- Stage 1: safe, path-scoped direct file reads/writes through a **Memory Broker** into a sandbox/demo vault; atomic replace, symlink/path traversal checks, file locks and conflict version checks.
- Stage 2: consider Obsidian's community **Local REST API with MCP** or reviewed adapter only if installed and user-approved. The community server can read/write/delete vault files: never expose it beyond loopback, and prefer read-only / broker-owned scoped API rather than connecting every agent with a full-access vault key.
- Any MCP client/server must be permission-scoped, reviewed, pinned and tested with actual capabilities; verify compatibility with protocol revisions and Obsidian plugin updates.
- Do not confuse an Obsidian Sync subscription with access-control, backup or an authorization boundary. Back up with version history and test restoration independently.

### 4.5 Growth loop and measurable targets

`Capture → verify → stage → approve → retrieve → use → observe outcome → record failure/correction → propose skill/prompt change → offline eval → owner approves → versioned deployment → monitor regression`.

Maintain a small benchmark set for **memory retrieval precision**, **unsupported remembered claims**, **completion under task constraints**, **repeat-error count**, **credential leakage attempts**, and **owner intervention frequency**. No claim of model weight learning or autonomous self-improvement without explicitly training/evaluating a real model.

## 5. Voice and conversation

### 5.1 MVP cascade (privacy-first)

`Push-to-talk → audio capture (opt in) → VAD → local Whisper-family ASR → optional text correction → context retrieval → approved runtime model or deterministic task parser → sentence buffering → local VOICEVOX → playback`.

Treat `Groq-hosted Whisper` as an **alternative ASR provider**, not an extra necessary stage. Only send microphone recordings to Groq with opt-in and data policy acknowledgment. Groq's hosted Whisper turbo is fast but has pay-as-you-go/rate limits; use a provider adapter, not hardcoded keys.

**ASR adapter:** `transcribe(audio_ref, language='ja', privacy_tier) -> {text, confidence?, timecodes?, latency, provider}`. Compare Japanese **character error rate (CER)** on consented local recordings and name/number accuracy; do not rely only on marketing WER.

**TTS adapter:** `synthesize(text, voice_id, style, output_format) -> audio_chunks`. Prefer VOICEVOX local for Japanese MVP, optional Fish Audio and ElevenLabs for expressiveness and streaming. Check per-character/voice license and required credit for VOICEVOX; ElevenLabs commercial rights may require a paid plan; Fish Audio model, voice and cloning licenses must be verified separately. Never clone someone's voice without explicit permission.

### 5.2 Voice stages

- **V1:** push-to-talk; no always-on microphone; local test; safe stop; visible mic indicator; transcript opt-in.
- **V2:** local keyword/VAD detection with clear opt-in; noise handling; streaming TTS/chunking; session timeouts.
- **V3:** interruption (barge-in), echo cancellation, pronunciation lexicon, speaker-aware confirmation only as auxiliary UX (not identity authentication).
- **V4:** multi-device audio handoff and optional cloud speech model if user accepts recording/data exposure.

**Measure** p50/p95 time-to-first-audio, end-to-end latency, CER, speech output failures, interruptions, microphone false triggers, and per-minute cost. Start with internal engineering targets: median reply first-audio <= 3 seconds on the actual hardware if achievable; measure baseline first and revise target rather than promising it.

## 6. Task execution, safety and permission gates

### 6.1 Action risk tiers

| Tier | Examples | Authorization |
|---|---|---|
| R0 Read only | local date, approved note search, dashboard lookup | Allowed if ACL permits; log sensitive reads |
| R1 Local reversible | create draft note, add task, local summary | May run within scoped approved rules; undo available |
| R2 External/meaningful | send email/LINE, SNS post, share file, modify device, reveal private data to cloud | Explicit scoped approval for exact action and target |
| R3 Irreversible/high stakes | payment, purchase, deleting many files, schema drops, account/permission changes, opening public ports, executing unreviewed code | Human approval each event, restricted tool, protected execution path; some remain disabled |

Voice instruction **is not** equivalent to required owner approval. Confirm via authenticated UI. Approval record must bind a digest of exact canonicalized action parameters, target, risk tier, owner, expiry and **single-use** nonce. Editing the proposal invalidates approval.

### 6.2 Security principles

- Least-privilege token per connector; local secrets store; credentials never enter prompts, logs, Obsidian or model handoffs.
- Fail closed if authentication, policy check, provider response, cost estimate or verification is uncertain.
- Network egress allowlist; no global filesystem paths, shell escapes, unsafe plugin auto-installs, or arbitrary `curl | sh` without human-controlled review.
- Human-readable dry-run previews; `cancel`/kill switch; encrypted backups and proven restore; retention/deletion procedures; audit tamper detection.
- Prompt-injection tests from notes, web research, transcripts and MCP tool descriptions; SSRF/path traversal tests for webhooks; single-use signed webhook event IDs; idempotent side-effect API calls.
- **Model cannot approve its own proposals**, alter policy code, change billing settings, downgrade test thresholds, expose microphone/camera, or make scope expansions.

### 6.3 Job state machine

`received → validated → planned → awaiting_approval → queued → executing → verifying → completed` with `blocked`, `failed`, `cancelled`, `needs_manual_review`, `compensating` branches. Persist every transition transactionally. Retries exponential, bounded, idempotent; no retry for ambiguous payments/publication unless a postcondition check proves safe.

## 7. Domain data model

SQLite bootstrap or PostgreSQL tables:

- `tasks`, `task_events`, `projects`, `goals`, `inbox_items`.
- `agent_registry`, `provider_capabilities`, `provider_usage`, `quota_observations`, `handoffs`.
- `jobs`, `job_steps`, `action_proposals`, `approvals`, `tool_executions`, `audit_events`, `outbox`.
- `memory_documents` (vault URI, hash, status, provenance, sensitivity, revision, verification), `memory_revisions`, `memory_conflicts`, `memory_tombstones`.
- `devices`, `device_readings`, `voice_sessions`, `notification_receipts`.
- `sns_sources`, `sns_drafts`, `sns_publication_proposals`, `sns_publication_receipts`, `sns_metrics`.
- `evaluations`, `test_cases`, `agent_feedback`, `skill_proposals`, `release_versions`.

Minimum common fields: `id` UUID, `owner_id`, ISO-8601 UTC timestamps, source, correlation ID, version/ETag, privacy class, status, audit metadata. Prepare migration and backwards-compatibility tests.

## 8. SNS + note knowledge-to-publication pipeline

The user-provided SNS guide describes `Grok trends → Google Drive → Muse draft → human publish`. **Do not assume scheduled Grok bot, Drive relay or consumer Muse API already exist.** Implement a provider-neutral workflow and add actual connectors only with evidence.

1. **Acquire** owner-authorized trend sources: manual URLs, available public feeds, official platform research tools, or explicitly authenticated Grok/Muse exports; store source links, dates, rights and retrieval provenance in `09-SNS/Sources` or staged DB.
2. **Research** with JARVIS/Claude/Codex/Gemini; distinguish cited facts from unverified trends and personal opinion. No scraping private content or violating platform limits.
3. **Draft** note longform article / Instagram carousel or Reel script / Threads post with platform-specific voice. If Muse consumer experience offers unique research features, use it manually and import approved exports; Muse Code/Model API may automate drafting only if developer auth and cost are approved.
4. **Quality gate:** factual checks, rights/originality, outbound links, media formats, sensitive data removal, platform rules, claims about revenue/engagement, duplicate detection. Store exact preview.
5. **Approval:** owner approves the exact platform, account, media, copy, links, schedule and publication mode; never generic 'post anything' approval.
6. **Publish only via an authorized official connector**; when unavailable, produce review-ready export and instruct owner to publish manually. No fake success.
7. **Postcondition:** verify actual public URL, rendered caption/media, timestamp and status; log receipt. If no verification, mark `publication_unknown` and avoid blind retry.
8. **Review:** after 24h / 72h / 7d record impressions, saves, follows, link clicks and attributable conversions; avoid claiming causal growth from a single unreplicated test. Save learnings to Obsidian review queue.

**note is also a source of operator practice, not a direct instruction feed.** Read notes critically: personal experience is a case study, not a guaranteed vendor capability. Store source date, author, claim and what was verified in official docs.

## 9. Computer, smartphone and IoT

- Default PC: Windows + WSL2 + Docker only where justified. Keep Linux workspace away from sync mount/performance hazards; never delete OneDrive folders or modify PowerShell policy system-wide without owner authorization.
- Mobile: local authenticated responsive UI first; use a private-network solution if owner explicitly enables access; public webhooks need separate isolated HTTPS ingress, replay protection and rate limits.
- IoT: micro:bit/sensors publish **read-only telemetry first**, timestamped units and device identity; commands/actuators require per-device allowlisted capability and R2/R3 approvals. Offline and device disconnect are normal states.
- Future camera/desktop vision: per-session permission, visible indicator, privacy masks, no covert recording or biometric identification assumptions. Computer-use automation runs in isolated sandboxes with action screenshots/receipts and pause on unexpected states.

## 10. Observability, budgets, tests and quality gates

### 10.1 Costs

No paid calls by default. `billable_enabled=false`, `daily_usd_cap=0`, `monthly_usd_cap=0` and `auto_top_up=false` until explicitly approved. Record provider/model/input/output, estimated and observed charges when available. Show unknown charges as unknown. Consumer CLI availability and developer API billing are different entitlements; never infer subscription rights from a CLI being installed.

### 10.2 Testing

At minimum: unit, integration and contract tests; `pytest`/typecheck/lint; sample vault plus corrupted document fixtures; memory recall precision and conflict detection; fake model/provider adapters and network failures; secret scanning; path traversal, symlink escape and prompt injection; quota exhaustion and failover; voice-on/off; approval digest replay/expiry; write conflicts; worker crash and resume; SNS publication_unknown; DB migrations; verified restore. Add accessibility/keyboard support for any GUI.

### 10.3 Measurable exit criteria (engineering targets, not observed outcomes)

- M1: 100% of critical fixture cases pass; Inbox note can be created, staged, reviewed, found, exported and forgotten in demo vault; no secret in test artifacts; restore demo succeeds.
- M2: no unapproved external side effects in adversarial action tests; after worker restart, jobs resume or reconcile without duplicate action.
- M3: one provider mock + one authorized real adapter, clear limit/billing counters and blocked status when unavailable; all handoffs cite inputs.
- M4: benchmark memory retrieval for a curated set of 30–50 questions; target >= 85% grounded recall with citations, no false owner-claims in test set; tune using observed baseline.
- M5: a Japanese voice conversation end-to-end; record actual p50/p95 first-audio, CER, privacy settings, and no auto recording without opt-in.
- M6: one SNS draft approved and optionally posted via a legitimately supported connector; actual URL and caption verified; no duplicate posting.
- M7+: repeated user value, positive opt-in feedback and declining preventable error rate documented over several weeks.

## 11. Development method and repository layout

```text
jarvis/
  CLAUDE.md                  # concise Claude Code project rules
  AGENTS.md                  # concise Codex project rules
  docs/JARVIS_MASTER_SPEC.md
  docs/ROADMAP_JP.md
  docs/RESEARCH_NOTE_JP.md
  docs/FINAL_VISION_JP.md
  docs/OPERATIONS_RUNBOOK_JP.md
  prompts/START_CLAUDE_CODE.md
  prompts/START_CODEX.md
  prompts/AGENT_HANDOFF.md
  config/providers.example.yaml
  config/policy.example.yaml
  src/jarvis/{api,domain,memory,orchestration,providers,voice,tools,security,storage,observability}/
  tests/{unit,integration,security,e2e,fixtures}/
  templates/JARVIS_Vault/
  scripts/                      # setup, safe checks, backup, restore
  .github/workflows/            # optional CI after local tests
```

**Development session protocol:** discover actual environment/repo → choose current milestone and smallest vertical slice → inspect design & source versions → show plan/security/test/rollback → implement scoped patch → run real tests → stage candidate knowledge or architectural decision → report what changed, what passed/failed, spent/estimated cost, residual risk and next milestone. Never rewrite functioning architecture merely to follow a trend.

## 12. Schedule and staged rollout

See `docs/ROADMAP_JP.md` and the spreadsheet. Target **approximately 20–28 weeks** at part-time capacity; this is a planning assumption rather than a delivery promise. Never automatically unlock a later milestone based only on a date. Quality gate + owner permission control sequencing.

## 13. Release conditions for the ultimate form

JARVIS 4.x is a **private personal AI operating layer**, not AGI. Ultimate user experience is: speak or type to ask a concise goal; JARVIS identifies context and knowledge, proposes a plan, silently carries out only permitted reversible actions, prompts for precise approvals where needed, verifies results, remembers an approved useful lesson, summarizes what changed, and continues safely after reboots, model downtime, or disconnection. The owner can inspect or erase knowledge and stop activity instantly. See `docs/FINAL_VISION_JP.md`.

## 14. Sources and verification anchors

All vendor-specific design assumptions should be checked afresh before activation:

- Anthropic Claude Code docs: https://code.claude.com/docs/en/memory and https://code.claude.com/docs/en/settings
- OpenAI coding/agents docs: https://developers.openai.com/api/docs/guides/agents and https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex
- Gemini CLI auth and quota: https://geminicli.com/docs/get-started/authentication/ and https://geminicli.com/docs/resources/quota-and-pricing/
- Hermes Agent docs: https://github.com/NousResearch/hermes-agent and https://github.com/NousResearch/hermes-agent/blob/main/website/docs/getting-started/quickstart.md
- Groq speech recognition / rate limits: https://console.groq.com/docs/speech-to-text and https://console.groq.com/docs/rate-limits
- VOICEVOX engine and licenses: https://github.com/VOICEVOX/voicevox_engine and https://voicevox.hiroshiba.jp/term/
- Fish Audio: https://docs.fish.audio/api-reference/introduction.md and https://docs.fish.audio/developer-guide/models-pricing/pricing-and-rate-limits.md
- ElevenLabs: https://elevenlabs.io/docs/ja/overview/capabilities/text-to-speech
- Obsidian community REST/MCP: https://github.com/coddingtonbear/obsidian-local-rest-api
- Meta Muse consumer (2026-10-23 Japan): https://about.fb.com/ja/news/2026/10/muse-personal-ai-agent-launches-in-japan/
- Meta developer: https://dev.meta.ai/docs/overview and https://dev.meta.ai/docs/muse-code and https://dev.meta.ai/docs/pricing-rate-limits
- MCP specification update (2026-07-28): https://blog.modelcontextprotocol.io/posts/2026-07-28/
- Japanese note field research: see `docs/RESEARCH_NOTE_JP.md` for article dates, context, limitations and lessons.
