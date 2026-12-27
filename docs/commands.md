# Command reference

[Quickstart](quickstart.md) · [Configuration](configuration.md) · [Review workflow](workflow.md)

Run commands from the repository root with `uv run` before `meeting-notes`.
Replace `FILE` with a recording and `JOB_DIR` with the job path printed by
`process`. Quote paths that contain spaces. Use `--help` after a command to
see its options.

## High-Level Workflow
| Command | Description |
|---------|-------------|
| `meeting-notes configure` | Interactive setup wizard |
| `meeting-notes process FILE` | **Main command** — full pipeline execution |
| `meeting-notes process FILE --dry-run` | Show pending stages without creating files or probing providers |
| `meeting-notes process FILE --profile NAME` | Overlay a bundled profile or a YAML file for this run |
| `meeting-notes process FILE --resume` | Reuse completed work in the original job when inputs match |
| `meeting-notes process FILE --no-resume` | Start fresh in a separate job without replacing previous work |
| `meeting-notes process FILE --from STAGE` | Start at a stage if its prerequisites are valid |
| `meeting-notes process FILE --force-stage STAGE` | Rerun this stage and later ones, repairing stale prerequisites first |
| `meeting-notes process FILE --no-finalize-names` | Skip final publication; `--finalize-names` explicitly enables it |
| `meeting-notes process FILE --num-speakers N` | Use a known exact speaker count for this run |
| `meeting-notes process FILE --min-speakers N --max-speakers N` | Bound automatic speaker counting for this run |
| `meeting-notes doctor` | Check environment, dependencies, and tool integrity |

## Resume or repeat work

```powershell
uv run meeting-notes process "$recording" --dry-run
uv run meeting-notes process "$recording" --resume
uv run meeting-notes process "$recording" --force-stage summarize
```

By default `project.resume` controls reuse. Each completed stage gets a
checkpoint. `--dry-run` lists each enabled stage with a reason for running
or reusing it. Resume reads the saved outputs to verify SHA-256 checksums,
so previewing long recordings may take time. Changed settings, a missing or
damaged output, or an interrupted stage restart work at that stage. For
example, a damaged minutes export does not require new transcription.

Jobs from before 0.1.4 lack output checksums. Ordinary resume rebuilds those
stages once. Use `--from` only if you trust the earlier completed outputs.
It cannot bypass a known checksum mismatch.

Use either `--from` or `--force-stage`, not both. The order is `prepare`,
`transcribe`, optional `diarize`, `merge`, then `summarize`, `render` and
`finalize` when enabled. Transcript-only runs stop at `merge`. If a stage
is disabled, select a different stage or change the configuration first.

A new job gets a numbered suffix if the original directory exists. `--resume`
targets the original directory, not a numbered copy. Concurrent processing
of the same recording in the same data directory fails immediately.
`speakers apply`, `clarify apply` and `clean` share this lock, including
for numbered copies. Wait for the first writer to finish before retrying.
Lock files under `meetings/.locks/` can
remain after exit and do not indicate an active process.

Before copying or normalizing, the command checks the dependencies needed
by pending stages and estimates space for audio and recording copies.
Allow extra space for temporary chunks, model downloads and exports.

## Inspect and retry jobs

```powershell
uv run meeting-notes jobs list
uv run meeting-notes jobs status "$job" --json
uv run meeting-notes jobs retry "$job" --dry-run --json
uv run meeting-notes jobs retry "$job" --verbose
```

Set `$job` to a directory printed by `jobs list`. Listing and status read
saved checkpoints, not live progress. Both accept `--json`. A job compacted
with `clean --final-only` no longer has a manifest and cannot be retried.

`jobs retry` resumes that directory, even for a numbered run. Use the same
working directory, `--config` and `--profile` as the original run. Retry
uses current settings, keeps a recorded `--local-only` restriction, and
requires `--copy-to-input` again for external exports. If the original is
missing, retry can use a verified job copy, but not for external exports
or in-place naming. A different recording requires a new `process` run.

For automation, `process FILE --dry-run --json` and `jobs retry JOB_DIR
--dry-run --json` emit `source`, `job_dir`, `copy_source` and an ordered
`stages` array. Each stage has `stage`, `action` (`run` or `reuse`) and
`reason`. `--verbose` (`-v`) writes diagnostics to stderr. Exit codes are
0 for success, 1 for processing or job errors, 2 for invalid CLI usage,
and 130 for cancelled processing stages.

## Job Review & Refinement
| Command | Description |
|---------|-------------|
| `meeting-notes speakers template JOB_DIR` | Create or locate editable `speakers.yaml` map |
| `meeting-notes speakers apply JOB_DIR` | Apply speaker names, re-summarize, and publish |
| `meeting-notes clarify template JOB_DIR` | Create editable `clarifications.yaml` from open AI questions |
| `meeting-notes clarify apply JOB_DIR` | Apply answers: correct glossary & transcript, re-summarize, publish |
| `meeting-notes glossary promote JOB_DIR` | Promote job glossary terms into global `config/glossary.yaml` |
| `meeting-notes clean JOB_DIR --final-only` | Transactionally retain only final recording, notes, and transcript |

## Management & Diagnostics
| Command | Description |
|---------|-------------|
| `meeting-notes config [show/status/edit/reset]` | Display, inspect, edit, or reset application configuration |
| `meeting-notes models [list/status/info/download/verify]` | List, check, download, or verify Whisper model integrity |
| `meeting-notes runtime [status/install]` | Check runtime status or install whisper.cpp CPU/Vulkan/CUDA binaries |
| `meeting-notes cache [status/migrate]` | Inspect project storage or transactionally migrate legacy Whisper assets |
| `meeting-notes asr setup/status` | Provision or inspect GPU Qwen3-ASR plus project-local alignment |
| `meeting-notes diarization setup` | Provision Community-1 from Hugging Face or a portable backup, with optional ROCm acceleration |
| `meeting-notes diarization status` | Show model/runtime readiness and total project-local storage |
| `meeting-notes diarization remove-runtime` | Remove the project-local ROCm runtime and return diarization to CPU |
| `meeting-notes naming [preview/finalize]` | Preview or finalize output file naming |
| `meeting-notes resources show` | Display memory and resource allocation estimates |
| `meeting-notes summarizers test` | Test summarizer adapter configuration with a test prompt |

## Run one stage

`prepare FILE` inspects and normalizes the input. Subsequent commands take a
job directory, not the original recording:

```powershell
uv run meeting-notes transcribe "$job"
uv run meeting-notes diarize "$job"
uv run meeting-notes merge "$job"
uv run meeting-notes summarize "$job"
uv run meeting-notes render "$job"
```

Skip disabled stages. For most reruns, prefer `process FILE --from STAGE`.
See [benchmark instructions](performance.md#reproducing-the-benchmark) for
comparing engines, and [cleanup options](storage.md) before removing files.

## Scripting

`doctor --json` and the `models`, `runtime`, `cache`, and `diarization`
`status --json` commands write JSON to stdout, separate from diagnostics.

For scripts, `uv run meeting-notes config show --json` writes the resolved
configuration, including defaults, to stdout. Errors go to stderr and return
a nonzero exit code. Review the output for private paths and command arguments
before sharing it.

```powershell
$report = uv run meeting-notes doctor --json | ConvertFrom-Json
$report.configuration
```
