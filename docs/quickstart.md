# Your first recording

Meeting-notes runs from a checkout. Start with a short recording and choose
whether you want only a transcript or also generated minutes. The examples
use PowerShell; replace the recording path with your own.

## 1. Install and check the tools

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[FFmpeg](https://ffmpeg.org/download.html) with FFprobe. From the repository
root, run:

```powershell
uv --version
ffmpeg -version
ffprobe -version
uv sync --locked
uv run meeting-notes --version
```

`uv` manages the required Python 3.12 environment. Keep running commands from
this directory: relative model and job paths depend on the working directory.

## 2. Choose the output

```powershell
uv run meeting-notes configure
```

For a first run, choose CPU and accept the runtime and model installation
prompts. Choose `ko` for mostly Korean speech, `en` for English, or `auto`
when the dominant language is unknown. Downloads can be large.

- **Transcript only:** disable summarization and speaker diarization. This
  avoids provider login and gated speaker models.
- **Meeting minutes:** install and sign in to a supported CLI before opening
  the wizard (for example, `codex login`). A provider can receive transcript
  text. For local Markdown, run [Lemonade](summarization.md#amd-lemonade-local-summarization)
  on this machine. Its output does not support the structured review workflow.
- **Speaker labels:** enable diarization and complete the
  [speaker setup](diarization.md) before processing. Without it, leave this
  option off. Speaker identification and summarization are independent.

Already configured? Inspect `uv run meeting-notes config status` instead of
replacing your settings. For unattended setup, read the
[CPU defaults and overwrite rules](configuration.md#choose-a-setup-method).

## 3. Verify and process

```powershell
uv run meeting-notes doctor
$recording = 'C:\Recordings\meeting.m4a'
uv run meeting-notes process "$recording" --dry-run
uv run meeting-notes process "$recording"
```

Check the configured runtime and model in `doctor`. If anything is missing,
follow the [engine setup instructions](transcription.md). The dry run shows
planned stages without transcribing the recording.

Before transcription and diarization start, `process` prints an estimated wall-clock
time for each, based on this machine's own history of prior runs with the same
backend/device/model (median real-time factor from completed jobs in `data/meetings/`).
The first run with a given configuration has no history to draw on, so it prints
"no timing history yet" instead of a guess; every completed run afterward improves
the estimate for next time.

## 4. Find and review the result

Use the exact `Job:` directory printed by the command. Look under `transcript/`
for merged text. A finalized publication lives under `output/finalized/` in a
generation directory. See [output files](workflow.md#output-files) for the
layout and [review workflow](workflow.md) for speaker names and clarifications.
Keep the job manifest and sidecars until review is complete.

## Reference

- [Commands and scripting](commands.md) · [Configuration and languages](configuration.md)
- [Transcription](transcription.md) · [Diarization](diarization.md) · [Summarization](summarization.md)
- [Storage, cleanup and Windows model transfers](storage.md)
- [Architecture and privacy](architecture.md) · [Performance measurements](performance.md)
- [Contributing and manual CI](../CONTRIBUTING.md) · [Project overview](../README.md)
