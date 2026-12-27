# Speaker diarization

[Quickstart](quickstart.md) · [Command reference](commands.md)

Diarization is optional and uses the local
[`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
pipeline. Install the optional dependencies, then run the guided setup:

```powershell
uv sync --locked --extra diarization
uv run meeting-notes diarization setup
uv run meeting-notes doctor
```

The setup command uses Hugging Face's browser device-login flow, opens the
Community-1 conditions page when approval is still needed, downloads the model
under `./cache/diarization/models/`, and writes its absolute path to configuration.
Users must personally accept gated-model conditions in the browser; the application cannot
accept them on their behalf. No manual `HF_TOKEN` environment variable is
required.

CPU is the only default diarization device. The removed `auto` value is invalid;
existing configurations must change it to `cpu`, `rocm-hybrid`, or `cuda`.
`configure`, `config status`, and `doctor` probe for optional native-Windows AMD
acceleration and print an opt-in command when the prerequisites are available.

## Optional AMD ROCm hybrid acceleration

Architecture and device responsibilities are summarized in
[Architecture](architecture.md). Current CPU timing and the known shared
Qwen/pyannote runtime measurements are recorded in
[Performance measurements](performance.md#controlled-240-second-diarization-comparison).

On supported Windows 11 AMD hardware, first install the driver/HIP prerequisites
from AMD and install the normal diarization extra. Then explicitly provision the
project-local runtime:

```powershell
uv sync --locked --extra diarization
uv run meeting-notes diarization setup --acceleration rocm-hybrid
uv run meeting-notes diarization status
```

Setup displays the destination, available disk space, approximately 2.1 GiB of
downloads, approximately 6.1 GiB installed size, and a 9 GiB peak free-space
requirement before continuing. The confirmation defaults to yes; use `--yes` for
non-interactive provisioning. Failed staging installs are removed. The accelerated
worker deliberately keeps segmentation and clustering on CPU and moves only
speaker embeddings to the AMD GPU in FP32. It does not silently fall back to CPU.
The shared managed environment is stored under `./cache/runtimes/`, is pinned to
pyannote.audio 4.0.7 and AMD's Windows PyTorch 2.9.1+rocm7.2.1 packages, and can
also contains the Qwen forced-alignment Transformers profile. Readiness checks validate each
installed profile independently.

AMD's supported Windows PyTorch instructions and prerequisites are maintained at
<https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html>.
Automated provisioning in meeting-notes currently supports native Windows only.

To reclaim the runtime storage while keeping the model, run the command below.
Removal is refused while Lemonade Qwen alignment is configured to share the runtime:

```powershell
uv run meeting-notes diarization remove-runtime
```

This changes `diarization.device` to `cpu` and clears
`diarization.rocm_gpu_runtime_path`.

## Offline setup from a model backup

A portable backup satisfies the gated-model requirement without logging in on the
destination computer:

```powershell
uv run meeting-notes diarization setup `
  --model-archive "D:\Transfer\meeting-notes-diarization-community-1.zip" `
  --acceleration rocm-hybrid
```

The archive sidecar is checked when present and every payload file is always
verified against the checksum inventory stored in the archive. Runtime packages and
credentials are never restored from a model backup. An already-restored valid
model is also detected and reused by a later setup command.

After `doctor` reports diarization as ready, resume an existing transcription
without rerunning ASR:

```powershell
uv run meeting-notes process "<audio-file>" --from diarize
```

Community-1 detects the number of speakers automatically. The default configuration
keeps a minimum of two speakers but does not impose a maximum. When attendance is
known, an exact count generally gives the pipeline a better constraint:

```powershell
uv run meeting-notes process "<audio-file>" --num-speakers 10
```

For variable attendance, provide either or both bounds for that invocation. These
options override the loaded configuration in memory and do not rewrite it:

```powershell
uv run meeting-notes process "<audio-file>" --min-speakers 4 --max-speakers 10
```

`--num-speakers` cannot be combined with `--min-speakers` or `--max-speakers`.
The resolved speaker policy is shown by `--dry-run` and recorded in the diarization
stage runtime metadata.

An already-downloaded pyannote pipeline can instead be selected with
`diarization.model_path`; in that mode the application does not require
`HF_TOKEN`. Obtaining the official Community-1 files initially still requires
accepting the model's conditions.

For another Windows machine, see [model transfers](storage.md#transferring-models-between-windows-computers).
