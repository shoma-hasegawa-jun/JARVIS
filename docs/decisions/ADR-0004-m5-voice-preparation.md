# ADR-0004: M5 voice preparation (no install, no microphone)

- **Status:** Preparation slice implemented 2026-11-18 (owner: 「M5の準備を始める」), while the M4 exit is
  still **not** met (ADR-0003; held-out set 3 pending). M5 itself is not started: no speech engine is
  installed, no model downloaded, no microphone opened.
- **Context:** Spec §5.1 (push-to-talk cascade, ASR/TTS adapters, Groq only with opt-in), §5.2 V1
  (push-to-talk, no always-on microphone, safe stop, visible indicator, transcript opt-in; measure
  p50/p95 first-audio, CER), §6.1 (voice instruction is not approval), roadmap M5 exit (Japanese
  real-device conversation, recording made explicit, latency/CER measured, stoppable).

## Decision

- `jarvis.voice.loop.VoiceLoop.run_file()` runs one turn on an **audio file the owner chose**:
  ASR adapter → `Recall.ask` (approved memory, `internal` scope) → deterministic spoken reply
  (`compose_reply`: the cited note's title and excerpt, or "not found" plus at most one related title)
  → sentence-by-sentence TTS → sink. It records `asr_ms`, `recall_ms`, `first_audio_ms`, `total_ms`.
- Policy (default-deny allowlist): `voice.file_input` R0 allowed; `voice.microphone` and
  `voice.cloud_asr` R2, **disabled** — refused even with an approval until the owner enables them.
- Privacy: the recognised text is returned to the caller for display but is **not stored** unless
  `transcript_opt_in` (the recall log keeps a placeholder; `Recall.ask(log_text=False)`); the
  `voice.turn` audit event holds status, timings and counts only. The chosen file is never moved or
  deleted. Private notes are not read aloud and withheld matches are not announced (speech can be
  overheard); the recall scope must equal the voice config's scope.
- Voice is never approval: a turn only runs recall (R0). A command-like transcript is searched for,
  never executed (tested with "delete the gym note").
- Stop: `CancelToken` checked before each stage and between sentences; `on_state` reports
  transcribing / thinking / speaking / idle / stopped for a UI indicator.
- Measurement: `jarvis.voice.metrics` — CER after NFKC, case folding and removal of spaces and
  punctuation; nearest-rank p50/p95; `evaluate_asr` over (file, reference) pairs the owner lists.
- Adapters stay the M1 interfaces (`ASRAdapter.transcribe`, `TTSAdapter.synthesize`) with mocks.

## Not decided here (each needs the owner)

1. Which local ASR (faster-whisper or whisper.cpp) and model to install, after a version, license
   and hash check like ADR-0003's model locks.
2. VOICEVOX engine install, and the character/voice terms (credit requirements) for the chosen voice.
3. Enabling `voice.microphone` (push-to-talk only, visible indicator, no always-on capture).
4. Consented recordings of the owner's voice for CER; where they are kept and when deleted.
5. Any cloud speech (Groq, Fish Audio, ElevenLabs): disabled, zero budget.

## Consequences

The full V1 turn is testable now without audio hardware; real latency and CER cannot be claimed until
an engine is installed and measured on this PC.

## Update 2026-11-18: step 3 — real local ASR (whisper.cpp b5454 + kotoba-whisper v2.0 q5_0)

Owner: 「段階3を承認」. `jarvis.voice.whisper_cpp.WhisperCppASR` runs `whisper-cli.exe` on one file
(Japanese only, no timestamps or progress output, timeout, private temporary working directory). The
executable, every DLL and the model are fully hash-checked when the adapter is created; before each
call their size and modification time are compared and any change forces a full re-hash. (The request
said "hash on every call"; re-hashing the 538 MB model each time would add about a second, so this
cheaper check that still catches a change was used instead.)

Measured on this PC (i7-1355U, CPU only), public sample clips (not the owner's voice):

| Setting | 5-s clip | 10-s clip | Output vs default |
|---|---|---|---|
| default (4 threads, beam 5, full 30-s window) | 23.5 s | 26.1 s | (reference) |
| 8 threads, beam 5, full window | 18.8 s | 20.4 s | identical |
| 8 threads, greedy, `-ac 768` (about 15 s window) | 10.5 s | 11.0 s | small differences |
| 8 threads, greedy, `-ac 384` (5 clips) | p50 6.3 s, p95 6.5 s | — | unstable: repetitions, wrong sentences |

whisper.cpp's own timing shows the cost is the encoder: 7.7 s of 8.2 s at `-ac 768` (model load
0.45 s, decoding < 0.1 s). kotoba-whisper v2.0 keeps the full large-v3 encoder, so this model cannot
reach the spec's internal target (median first audio <= 3 s) on this CPU. A full turn with real ASR and
mock TTS worked end to end (heard the clip, answered from a matching note): first audio 23.2 s with
the default adapter settings (8 threads, beam 5, full window), almost all ASR.

CER was not measured: the sample has no reference transcript. Options to reach conversational latency,
each a separate owner decision: a smaller multilingual model (e.g. whisper small/medium, lower Japanese
accuracy), the BLAS build of the same release, or an OpenVINO build using the Iris Xe GPU.

## Update 2026-11-18: smaller models (owner: 「小さいモデルを試す」, 「2つとも取得」)

Fetched from `ggerganov/whisper.cpp` @ `5359861` (MIT), both matching the published LFS sha256 and added
to `config/asr-model.lock.json`: `ggml-small-q5_1.bin` (190,085,487 bytes) and `ggml-medium-q5_0.bin`
(539,212,467 bytes). `WhisperCppASR(model_path=...)` may only use a model listed in that lock.

Same public clips (five 5-s, two 10-s), adapter defaults (8 threads, beam 5, full window); "diff" is the
mean character difference from kotoba-whisper's output (not an error rate: there is no reference text):

| Model | 5-s p50 / p95 | 10-s clips | diff vs kotoba | Observed |
|---|---|---|---|---|
| kotoba-whisper v2.0 q5_0 | 18.7 / 19.0 s | 19.8, 19.9 s | — | best names and terms |
| whisper medium q5_0 | 13.5 / 20.2 s | 17.0, 16.1 s | 0.30 | one repeated sentence |
| whisper small q5_1 | 4.5 / 4.7 s | 6.3, 5.4 s | 0.34 | more name errors ("コンデル", "ピエチ") |
| small, greedy, full window | 3.6 / 3.8 s | — | — | "NLP" heard as "エネルピー" |
| **small, greedy, ~15-s window** | **2.2 / 2.3 s** | — | — | same text as greedy full window; stable |
| small, beam 5, ~15-s window | 2.6 / 2.6 s | — | — | dropped half a sentence on one clip |

Added `WhisperCppASR.fast()`: small q5_1, greedy, and `AUTO_AUDIO_CTX` (the ~15-s window only for WAV
audio of at most 14 s, otherwise the full window, so longer speech is never cut). It is the first setting
whose ASR time is under the 3-s first-audio target on this PC, at the cost of more misrecognitions.
The adapter's plain default stays kotoba-whisper (accuracy first) until the owner chooses.

## Update 2026-11-18: fast profile is the default (owner: 「速いsmallを標準に」)

`WhisperCppASR()` now defaults to whisper small q5_1, greedy decoding and the automatic window
(`config/asr-model.lock.json` `model`); `WhisperCppASR.accurate()` keeps kotoba-whisper v2.0 q5_0 with
beam 5 and the full window (`accurate_model`). Full voice turn with real ASR and mock TTS, public clips:
10-s clip heard correctly, answered from the matching note, first audio 2.03 s; 5-s clip misheard
"NLP" as "エネルピー" and the answer was `unknown` (a misrecognition led to "not found", not to a wrong
claim). Read-aloud (VOICEVOX, step 4) will add its own time to first audio.

## Update 2026-11-18: step 4 — local TTS (VOICEVOX engine 0.26.2)

Owner: 「やはり2週間を待たずに即日進めます。」 (waives the two-week age rule for this release, published
2026-11-14), then 「7zr.exe を使って」. `voicevox_engine-windows-cpu-0.26.2.7z.001` (1,894,232,642 bytes)
matched the GitHub sha256. Windows `tar` (libarchive 3.8.9) cannot read 7z, so the official standalone
`7zr.exe` 26.05 (ip7z/7zip, 602,624 bytes, GitHub sha256 matched) was used: the archive listing showed
1,471 entries all under `windows-cpu/`, no absolute or `..` paths, one executable (`run.exe`). 1,258
files (2.26 GB) are locked in `config/tts-engine.lock.json`.

The engine was started with `--host 127.0.0.1 --port 50021 --disable_mutable_api --cors_policy_mode
localapps`; it listened only on 127.0.0.1:50021 (no UDP, no outside connections), and was stopped after
the measurements. It created one file outside ./var: `%LOCALAPPDATA%\voicevox-engine\voicevox-engine\
presets.yaml` (2 bytes). `jarvis.voice.voicevox.VoicevoxTTS` only accepts http://127.0.0.1 (or
localhost/::1), uses no proxy, and exposes `credit` ("VOICEVOX:<voice>").

Measured (CPU): one ~25-character sentence 1.8–2.2 s (first call 3.4 s). Full turn with real ASR
(whisper small default) and real TTS, five public clips: first audio p50 4.17 s, p95 5.21 s (ASR ~2.1 s +
first sentence ~2 s); the two clips with a matching note were answered, the others were `unknown`. The
3-s target is not met yet; a shorter first sentence of the reply is the next lever. The test voice was
ずんだもん (id 3); the owner has not chosen a voice yet.

## Update 2026-11-18: two voices, switchable (owner: 「猫使ビィと、Voidollの2種をセットアップし、即時切り替えられるようにしてください。」)

Terms read before use (the engine's bundled `policy.md` and each full terms page):
- 猫使ビィ: credit "VOICEVOX:猫使ビィ"; commercial and non-commercial use allowed; no machine learning on the
  output; no political/religious use; must not act as 猫使ビィ without the rights holder; company commercial
  use needs prior contact (personal and internal use do not).
- Voidoll (Dwango): individuals only (companies not licensed in principle); credit
  "VOICEVOX:Voidoll(CV:丹下桜)"; no reverse engineering, analysis or machine learning; must not be mistaken
  for official #コンパス content or harm the character's image.

`config/voices.json` is the catalog (only these two; default 猫使ビィ, style ノーマル, ids 58 and 89).
`VoiceSelection.use()` writes `var/voice/active_voice.json` atomically; `SwitchingTTS` reads it before every
sentence, so a switch applies from the next sentence of a reply that is already playing. Before speaking it
checks both catalog voices against the engine's `/speakers` (UUID, name, style id) and refuses on a
mismatch. `python -m jarvis.voice.cli` lists voices with credits, switches, synthesizes to a WAV under ./var,
and starts/stops the engine (127.0.0.1 only, mutable API off, engine files hash-checked first).

Verified with the real engine: both voices synthesized; a full turn switched from 猫使ビィ to Voidoll between
sentences (first audio 4.08 s); the engine listened only on 127.0.0.1:50021 and was stopped afterwards.

## Update 2026-11-20: fixed openers synthesized ahead of time (owner: 「すすめてください。」)

Every reply now opens with a fixed sentence: 「記憶にありました。」 (then 「「<title>」に、次のように書かれています。」
and the excerpt) or 「承認済みの記憶には、答えが見つかりませんでした。」. `PhraseCacheTTS` keeps the WAV of the fixed
sentences (`loop.FIXED_PHRASES`) in memory, keyed by the active voice, and `VoiceLoop.prewarm()` synthesizes them
before the first turn. Only those allowlisted sentences are cached (no note text, transcript or personal data),
nothing is written to disk, and a voice switch never replays the old voice.

Measured with the real engine (127.0.0.1 only, stopped afterwards), whisper small, 猫使ビィ, the same five public
clips as before:
- Run 1 (engine just started): prewarm 72.5 s (the engine loads the voice on first use); first audio p50 2.88 s,
  p95 3.16 s.
- Run 2 (engine warm): prewarm 7.2 s; first audio p50 3.18 s, p95 3.71 s; answered turns finish in about 10 s.
- First audio is now ASR time + about 0.03 s: the wait for synthesis is gone (before: p50 4.17 s = ASR ~2.1 s +
  first sentence ~2 s). ASR itself took 2.6-3.7 s in these runs (2.1 s on 2026-11-18) while other applications
  kept the CPU about 50 % busy, so the 3-s target is met in run 1 but not reliably; the remaining lever is ASR.
- Single sentences on the warm engine: 1.7-4.1 s (猫使ビィ), Voidoll 3.0-3.5 s after a 6.1 s first call.

Correction (same day, after the RFC review in `docs/RFC_REVIEW_JP_2026-11-20.md`): the first-audio numbers above
measure the fixed acknowledgement 「記憶にありました。」, not the answer. `VoiceLoop` now also records
`first_content_ms`, the first audio of a sentence that carries note content (absent when the reply has none).
It was not separately measured in the runs above; from the per-sentence timings it is about ASR time plus one
synthesized sentence (2-4 s), i.e. roughly 5-7 s for an answered turn. Shortening that needs either faster ASR
or synthesis of the next sentence while the opener plays; neither is done yet.

Second correction (2026-11-20, bounded autonomy spec §8 review): `first_content_ms` was set by the source-title
introduction 「「…」に、次のように書かれています。」 (and, for an unknown answer, by the related-note mention), which
carry no answer content. `compose_reply_parts` now marks each sentence, and only sentences from the note body
count. The estimate above therefore understated the wait: the first body sentence follows the title sentence, so
it is about ASR time plus two synthesized sentences, roughly 7-12 s on the warm engine. This is an estimate from
the per-sentence timings, not a new measurement. Separately, the spoken excerpt is cut at 200 characters
(`MAX_SPOKEN_EXCERPT_CHARS`), which can drop the answer when it sits later in the 400-character excerpt; not yet
addressed.

