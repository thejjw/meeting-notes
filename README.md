# meeting-notes

Turn Korean and English meeting recordings into timestamped transcripts,
subtitles and Markdown minutes. Review speaker names, correct terminology and
publish revised notes without transcribing the recording again.

**[Start with your first recording](docs/quickstart.md)**

Transcription runs locally by default. Summarization is separate: provider
CLIs can send transcript text off the machine. For a local-only workflow,
disable summarization or point Lemonade at a local server.

## Run from a checkout

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and put
FFmpeg and FFprobe on `PATH`. Run these commands from the repository root:

```powershell
uv sync --locked
uv run meeting-notes configure
uv run meeting-notes doctor
uv run meeting-notes process "C:\Recordings\meeting.m4a"
```

For a first transcript, choose CPU, install the runtime and model, and skip
speaker identification and summarization. For meeting minutes, choose a
[summary provider](docs/summarization.md). To identify speakers, finish
[diarization setup](docs/diarization.md) before processing.

## Guides

| Task | Guide |
| --- | --- |
| Find the transcript, correct names or answer open questions | [Review and publish](docs/workflow.md) |
| Choose a language, device or model | [Configuration](docs/configuration.md) · [Transcription engines](docs/transcription.md) |
| Resume a job or use JSON output | [Command reference](docs/commands.md) |
| Clean up a job or move models to another machine | [Storage and transfers](docs/storage.md) |
| Compare CPU and GPU options | [Architecture](docs/architecture.md) · [Measurements](docs/performance.md) |

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [License](LICENSE)
