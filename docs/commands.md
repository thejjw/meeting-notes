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
| `meeting-notes process FILE --dry-run` | Show execution plan without running |
| `meeting-notes process FILE --from STAGE` | Resume pipeline execution from a specific stage |
| `meeting-notes process FILE --force-stage STAGE` | Re-run a specific stage |
| `meeting-notes process FILE --num-speakers N` | Use a known exact speaker count for this run |
| `meeting-notes process FILE --min-speakers N --max-speakers N` | Bound automatic speaker counting for this run |
| `meeting-notes doctor` | Check environment, dependencies, and tool integrity |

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
