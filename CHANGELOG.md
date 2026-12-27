# Changelog

All notable changes to meeting-notes will be documented in this file.

## [Unreleased]

## [0.1.5] - 2026-12-28

- Preview any cleanup with `--dry-run`. Stage cleanup accepts only known
  artifact directories inside a job.
- Input-side exports preserve existing files by numbering new copies.
  Processing verifies stored recordings and repairs missing or damaged copies.
- `jobs list`, `jobs status` and `jobs retry` inspect and resume specific jobs,
  including numbered runs.
- `process --dry-run --json` emits a machine-readable plan. Use `--verbose`
  for processing diagnostics and retry guidance.

## [0.1.4] - 2026-12-27

- Installed wheels include the summary prompts and JSON schemas. Processing,
  review and provider tests use the same defaults and report missing custom files.
- Resume verifies output checksums and repairs damaged stages. `--dry-run`
  explains what will run and why. Older checkpoints are rebuilt once unless
  you explicitly trust earlier outputs with `--from`.
- Speaker review, clarification review and cleanup now respect processing locks.
- Subtitle-only exports retain the JSON transcript needed for merging.

## [0.1.3] - 2026-12-27

- `process --dry-run` previews pending work without writing files, copying the
  recording or contacting providers.
- Resume reuses completed stages with matching inputs and available outputs.
  `--no-resume` keeps previous jobs intact. Invalid or disabled stage selections
  now fail instead of silently restarting the recording.
- `--profile` and `--[no-]finalize-names` override settings for a single run.
- Processing checks dependencies and available disk space before transcription,
  rejects concurrent processing of the same job and saves each stage atomically.

## [0.1.2] - 2026-12-27

- `configure --accept-defaults` now refuses to replace existing settings without
  `--overwrite`, which saves a backup. Interactive replacement defaults to no.
- Setup warns when Codex summarization needs installation or login.
- `doctor --json` and model, runtime, cache and diarization status JSON can now
  be piped directly to other programs.
- Use `uv sync --locked` for reproducible installs.

## [0.1.1] - 2026-12-27

- `config show --json` prints resolved configuration to stdout for scripts.
- `config status` explains how to finish incomplete setup instead of crashing.
- `--version` prints to stdout, and newly generated configurations record the
  package version in `setup.created_by_version`.

### Added
- Dedicated architecture and performance documentation, including controlled
  CPU/NPU/Vulkan/Qwen measurements from the AMD validation machine and an
  ROCm-hybrid diarization comparison against the CPU baseline.
- Experimental opt-in Qwen3-ASR 1.7B Q8 backend using Lemonade llama.cpp Vulkan
  by default, the project-local ROCm official 0.6B forced aligner, and no CPU fallback.
- `asr setup/status` provisioning and a Qwen feasibility benchmark matrix with
  clipped-input and per-run transcript artifacts.
- Project-local Whisper model/runtime storage and `cache status` / `cache migrate`
  commands for verified, transactional migration from the former per-user cache.
- Project-local native-Windows ROCm hybrid diarization: CPU segmentation and
  clustering with AMD GPU speaker embeddings in an isolated managed runtime.
- `diarization status`, `diarization remove-runtime`, and
  `diarization setup --model-archive/--acceleration` management flows.
- Direct, checksum-verified Community-1 backup restore during diarization setup.
- `process --num-speakers`, `--min-speakers`, and `--max-speakers` invocation-only
  controls for exact or bounded speaker diarization.
- `meeting-notes clean JOB_DIR --final-only` - preview and transactionally reduce a
  completed job to its finalized recording, Markdown meeting notes, and Markdown
  transcript; supports `--dry-run` and non-interactive `--yes`.
- `meeting-notes clarify template` / `clarify apply` - review AI-generated clarification
  questions (ASR mishearings, missing owners/dates, ambiguous terms) via an editable
  `clarifications.yaml` sidecar, then apply confirmed answers: correct the per-job
  glossary and transcript, re-summarize with the answers as authoritative context, and
  publish a new output generation.
- `meeting-notes glossary promote` - explicitly promote a job's glossary terms into the
  global glossary.
- Per-job glossary scoping (`<job_dir>/glossary.yaml`), layered over the global glossary
  at merge time, so corrections from one recording don't silently affect unrelated
  meetings.
- `user_clarifications` schema/prompt/render fields: `heard_text`, `user_answer`,
  `resolved`.
- `process` now prints an ASR/diarization time estimate before those stages run,
  derived from this machine's own timing history (`transcribe`/`diarize` stage
  durations recorded per completed job, matched by backend/device/model). Shows
  "no timing history yet" until a matching job has completed once.
- `process` now prints total elapsed wall time and, when the recording duration is
  available, the end-to-end real-time processing speed on completion.

### Changed
- Updated Codex summarization model presets to `gpt-6-luna` (default),
  `gpt-6.2-sol`, and `gpt-6.2-astra` across the configuration wizard, example
  configuration, and documentation.
- Updated pinned `whisper.cpp` runtime from `v1.9.1` to `v1.9.6` (with prebuilt
  binaries fetched from upstream release `b5907`, including Windows ARM64 CPU
  and updated CUDA archive filenames/checksums).
- Upgraded Python dependency lockfile (`uv.lock`) and widened `[build-system]`
  `uv_build` upper bound to `<0.14.0` in `pyproject.toml`.
- Lemonade Whisper acceleration now supports explicit Vulkan or NPU selection,
  validates Lemonade's exact recipe backend instead of its generic `gpu` label,
  and keeps local whisper.cpp CPU as the default baseline.
- Removed Lemonade ROCm transcription choices, including the Qwen fallback;
  Qwen transcription uses Vulkan while its forced aligner still requires the
  separate project-local Python ROCm runtime.
- Qwen Lemonade transcription now defaults to Vulkan on AMD, matching Lemonade
  11.5.1 backend preference.
- Qwen language selection now supports per-chunk automatic detection and all 11
  languages shared by Qwen3-ASR and its required timestamp aligner, with clear
  errors for ASR-only languages that cannot be aligned.
- The managed ROCm Python environment now lives under the shared project
  `cache/runtimes/` tree and tracks independently validated diarization and
  Qwen forced-alignment profiles.
- Removed the superseded native Python Qwen transcription backend and its CPU mode;
  verified Lemonade setup reclaims only the obsolete 1.7B Transformers weights.
- `project.cache_dir` is now the sole root for meeting-notes-managed Whisper models,
  whisper.cpp runtimes, build logs, and diarization assets on every platform.
- CPU is now the explicit diarization default. The ambiguous `device: auto`
  configuration is rejected with migration guidance.
- Managed diarization models and ROCm environments now live together under the
  project `cache/diarization/` tree, with storage estimates shown before provisioning.
- Local Community-1 diarization no longer imposes an eight-speaker maximum by
  default; `max_speakers: null` leaves automatic speaker counting unbounded.
- Diarization runtime metadata and `process --dry-run` now report the effective
  speaker-count policy.
- Glossary matching (`transcript/glossary.py`) now supports a layered
  global-then-per-job lookup via `load_layered_glossary`/`merge_glossaries`.
- Diarization stage now records its backend/device/model identity in the
  manifest (`stages.diarize.runtime`), mirroring what transcription already
  recorded, so both stages can be used for time estimation.

### Removed
- `meeting-notes feedback` - replaced by `clarify template`/`clarify apply`. The
  previous command read from paths that don't exist in the real job layout
  (`<job>/minutes/meeting-notes.md`, `job_manifest.json`) and stored the misheard/
  corrected term pair backwards, so glossary corrections were silently inert.

## [0.1.0] - 2026-07-22

### Added

#### Core Pipeline
- Audio inspection via FFprobe with metadata extraction
- FFmpeg audio normalization (mono, 16kHz, PCM WAV)
- ASR backend system with whisper.cpp, openai-whisper, faster-whisper adapters
- Transcript output in JSON, Markdown, SRT, and WebVTT formats
- Chunk transcript merging with overlap deduplication
- Glossary system for English term preservation
- Speaker diarization via pyannote.audio (optional)
- Speaker reconciliation with maximum-overlap assignment
- Deterministic meeting minutes rendering from summary JSON
- Filename finalization with date/topic naming and collision handling

#### Configuration
- Pydantic-based config model with discovery order
- Interactive first-run wizard with system diagnostics
- Resource catalog with whisper model memory estimates
- Profile system (safe-cpu, vulkan, amd-rocm, nvidia-cuda, balanced, accuracy)

#### Summarization
- Interchangeable summarizer adapter system
- Built-in adapters: Codex CLI, OpenCode, Mimo Code, Claude Code
- Generic local command adapter for custom AI tools
- Long transcript chunking for hierarchical summarization

#### Docker
- Dockerfile for whisper.cpp CPU build
- Docker wrapper for containerized transcription
- docker-compose.yml for easy management

#### CLI Commands
- `meeting-notes configure` - Configuration wizard
- `meeting-notes process` - Full pipeline
- `meeting-notes prepare` - Audio inspection/normalization
- `meeting-notes transcribe` - ASR transcription
- `meeting-notes diarize` - Speaker diarization
- `meeting-notes merge` - Transcript/diarization merge
- `meeting-notes summarize` - Summarization
- `meeting-notes render` - Minutes rendering
- `meeting-notes doctor` - Environment diagnostics
- `meeting-notes models` - Model management
- `meeting-notes config` - Configuration management
- `meeting-notes resources` - Resource estimates
- `meeting-notes benchmark` - Configuration comparison
- `meeting-notes naming` - Filename finalization
- `meeting-notes clean` - Artifact cleanup

#### Testing
- 160 unit and integration tests
- Tests cover: config, jobs, ASR, audio, transcript, summarization, minutes, naming, benchmarks, VAD

### Tested With
- Korean m4a files: 4.4MB (4:39), 28.3MB (30:17), 33.7MB (36:08)
- openai-whisper with large-v3-turbo model on CPU
- Docker whisper.cpp CPU build
