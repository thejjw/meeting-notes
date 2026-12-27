# Storage, cleanup and model transfers

[Quickstart](quickstart.md) · [Command reference](commands.md)

meeting-notes keeps processing data local, but a complete run can accumulate
recording copies, normalized audio, model files, transcripts, and several
publication generations.

## Project and job data

Paths such as `data_dir` and `cache_dir` are taken from the active configuration.
`project.cache_dir` is the authority for all meeting-notes-managed models and
runtimes. Relative paths are resolved from the directory where the command is run;
an absolute cache path is recommended when the config file is outside the project.
With the example defaults, the workspace contains:

| Path | Contents |
|------|----------|
| `./data/meetings/<job>/source/` | Optional copy of the original recording |
| `./data/meetings/<job>/audio/` | Normalized audio and chunks |
| `./data/meetings/<job>/asr/` | Raw ASR JSON, Markdown, and subtitles |
| `./data/meetings/<job>/diarization/` | Speaker turns and diarization artifacts |
| `./data/meetings/<job>/transcript/` | Anonymous and currently named transcripts |
| `./data/meetings/<job>/summary/` | Current structured JSON or local Markdown summary |
| `./data/meetings/<job>/output/` | Current minutes, publication generations, and compact run reports |
| `./data/meetings/<job>/logs/` | Retained tool or build logs when produced |
| `./cache/models/` | Managed Whisper and Qwen forced-aligner model files |
| `./cache/runtimes/` | Managed whisper.cpp and shared ROCm Python runtimes/build logs |
| `./cache/diarization/models/` | Project-local Community-1 model snapshots |

The job root also retains `manifest.json`, `speakers.yaml`, and speaker-template
backups. The manifest contains paths, timestamps, checksums, configuration
fingerprints, and publication provenance, but not API tokens.

With `copy_source_into_job` enabled, processing checks the stored recording
against the input hash. A missing or damaged copy is replaced only after the
new copy passes verification, even when no transcription work is needed.

Use `clean JOB_DIR --dry-run` before deleting artifacts. `--stage` selects
one directory: `audio`, `asr`, `diarization`, `transcript`, `summary`, `output`
or `logs`. Without `--stage`, ordinary cleanup retains `audio` and `source`.
Paths and links to other directories are not valid stage names.

Useful cleanup choices are:

```powershell
# Regenerate successfully, then remove superseded files recorded in the manifest.
uv run meeting-notes speakers apply JOB_DIR --map JOB_DIR/speakers.yaml --cleanup --yes

# After successful regeneration, also remove reproducible source copies,
# normalized audio, raw ASR, diarization artifacts, and logs.
uv run meeting-notes speakers apply JOB_DIR --map JOB_DIR/speakers.yaml --cleanup-all --yes

# Preview a safe final cleanup that keeps exactly the published recording,
# Markdown meeting notes, and Markdown transcript in the job root.
uv run meeting-notes clean JOB_DIR --final-only --dry-run

# Perform that final cleanup after showing the same preview and asking for confirmation.
uv run meeting-notes clean JOB_DIR --final-only

# Remove most derived data, including finalized output, while retaining source/.
uv run meeting-notes clean JOB_DIR --yes
```

Run final-only cleanup only after completing the
[speaker and clarification review workflow](workflow.md).
For speakerless jobs, replace `--map ...` with `--without-diarization`. Review
the job directory before cleanup. `clean --final-only` selects the newest active
pipeline, speaker-name, or clarification publication, verifies the three retained
files in a staging directory, and then replaces the job transactionally. Use
`--yes` to skip its confirmation in automation. It intentionally removes the
manifest, speaker map, JSON, subtitles, and regeneration artifacts, so later
corrections require processing the retained recording again.

Deleting a job directory does not remove the original recording, files exported
with `--copy-to-input`, backups, or provider history. Never remove the shared
`data/` directory unless every contained job is disposable.

## Per-user application data

| Platform | Location | Contents |
|----------|----------|----------|
| Windows | `%APPDATA%\meeting-notes\config.yaml` | User configuration |
| Linux | `${XDG_CONFIG_HOME:-~/.config}/meeting-notes/config.yaml` | User configuration |
| All | `~/.cache/silero-vad/` | Silero VAD model when that backend downloads it |

An explicit `--config`, `MEETING_NOTES_CONFIG`, or project-local
`meeting-notes.yaml` may select a different configuration file. Inspect
`meeting-notes config status` and `meeting-notes config show --resolved` before
scrubbing.

First-party managed cache directories live under `project.cache_dir` and can be
removed after meeting-notes processes have stopped; required runtimes and models
will need to be downloaded or rebuilt again. Older releases used the OS user cache.
Inspect and migrate those recognized assets with:

```powershell
uv run meeting-notes cache status
uv run meeting-notes cache migrate
```

Migration verifies models and runtimes in project staging, updates legacy absolute
references, and removes recognized legacy copies only after configuration is saved.
Unrecognized files are retained and reported. Removing the active configuration
does not remove jobs or caches, and removing jobs does not remove the configuration
or models.

## Provider and development data

Qwen model payloads and their Hugging Face download metadata are explicitly kept
under `project.cache_dir`. Hugging Face login credentials remain provider-managed
and may live outside the project. Claude,
Codex, custom launchers, OS credential managers, Git, `uv`, and Python tooling
may maintain their own configuration, authentication, caches, virtual
environments, and history outside the paths above. meeting-notes does not copy
those credentials into jobs or run reports. Use each provider's logout or
credential-management command when credentials must also be scrubbed.

Development commands may additionally create `.venv/`, `.pytest_cache/`,
`.ruff_cache/`, and tool-specific caches in or outside the repository. These
are not meeting records and may be removed when no development process is
using them.

## Transferring Models Between Windows Computers

The Windows transfer scripts create portable ZIP64 archives for large or gated
models. Archives contain model files and sanitized provenance only. They never
contain Hugging Face credentials, meeting data, user configuration, FFmpeg,
Python environments, or whisper.cpp runtime executables.

On the source computer, back up the configured Whisper model and diarization
pipeline:

```powershell
.\scripts\transfer-whisper-model-windows.ps1 -Action Backup
.\scripts\transfer-diarization-model-windows.ps1 -Action Backup
```

Use `-Model large-v3-turbo` to select a different installed managed Whisper
model, `-Archive C:\Backups\model.zip` to choose the output, or
`-CompressionLevel Fastest` for a faster but larger archive. Each backup writes
both a `.zip` and adjacent `.zip.sha256` file. Carry both files to the new
computer.

On the destination computer, install `uv`, clone the project, create or copy a
valid meeting-notes configuration, and restore:

```powershell
uv sync --locked --extra diarization
.\scripts\transfer-whisper-model-windows.ps1 -Action Restore -Archive D:\Transfer\meeting-notes-whisper-model.zip
.\scripts\transfer-diarization-model-windows.ps1 -Action Restore -Archive D:\Transfer\meeting-notes-diarization-model.zip
uv run meeting-notes doctor
```

Alternatively, pass the diarization archive directly to `meeting-notes
diarization setup --model-archive ...`; this restores the model into the project
cache and provisions the selected CPU or ROCm execution path in one flow.

Pass `-Config PATH` when the configuration is not at the normal per-user
location. Restore refuses to replace an installed destination unless `-Force`
is supplied. The Whisper model archive does not include whisper.cpp itself; use
`meeting-notes runtime install` or the configuration wizard to provision the
appropriate CPU or GPU runtime separately.

Checksums detect transfer corruption but are not signatures. Only restore
archives obtained from a trusted source. Hugging Face gated-model conditions
and all other model licenses continue to apply when archives are copied.
