# Transcription engines

[Quickstart](quickstart.md) · [Command reference](commands.md)

| Backend | Install | Notes |
|---------|---------|-------|
| `whisper_cpp` | Managed CPU/CUDA binary or Vulkan source build | **Default** |
| `lemonade` | Running AMD Lemonade Server | Opt-in Vulkan or NPU acceleration |
| `qwen3_asr_lemonade` | Lemonade Vulkan plus managed ROCm aligner | Experimental AMD GPU, opt-in |
| `openai_whisper` | `uv sync --locked --extra whisper-openai` | Python/PyTorch, opt-in |
| `faster_whisper` | `uv sync --locked --extra faster-whisper` | CPU/NVIDIA CUDA, opt-in |

The default `whisper_cpp` backend uses a pre-built Windows binary from [whisper.cpp releases](https://github.com/ggml-org/whisper.cpp/releases). No Docker or compilation needed for the common case.

## AMD Lemonade Whisper acceleration

Run `meeting-notes configure` and select **AMD Lemonade Vulkan** or
**AMD Lemonade NPU** to opt in. Vulkan is the recommended AMD GPU route when it
is available; NPU remains useful when GPU resources need to stay free. The wizard
supplies the standard server URL, `http://127.0.0.1:13305`; press Enter unless
your server uses a custom address.

Start Lemonade Server yourself before configuration or processing:

```powershell
lemonade status
lemonade backends install whispercpp:vulkan  # or whispercpp:npu
uv run meeting-notes configure
```

Once the server is reachable, the wizard can download, install, and load
`Whisper-Large-v3-Turbo` through Lemonade. Install the corresponding
`whispercpp:vulkan` or `whispercpp:npu` backend in Lemonade first. Large model
downloads require explicit confirmation. Meeting-notes does not start or stop
Lemonade, and it fails clearly rather than silently switching accelerators if
the server, model, or selected backend is unavailable.

Lemonade reports Vulkan as the generic device `gpu`; meeting-notes additionally
checks `recipe_options.whispercpp_backend` so that Vulkan and any other GPU
backend cannot be confused. ROCm is intentionally not offered for Lemonade
transcription. The portable slow baseline remains the default local
`whisper_cpp` backend with `runtime.device: cpu`.

See [Performance measurements](performance.md) for a controlled comparison
against local CPU Whisper and for the output-quality caveats.

Useful verification and provisioning commands:

```powershell
uv run meeting-notes doctor --smoke-test
uv run meeting-notes models download large-v3-turbo --backend lemonade --yes
```

The Lemonade adapter uses timestamped `verbose_json` responses, so subtitles,
speaker alignment, and evidence timestamps continue to work.

Long normalized WAV files are split before upload when they exceed the
`asr.backend_options.lemonade.max_upload_mib` server ceiling (100 MiB by
default). Meeting-notes reserves 10% for WAV headers, multipart overhead, and
chunk overlap, giving the default an effective audio budget of about 90 MiB.
Responses are shifted back to absolute recording time, overlap is removed at
chunk boundaries, and the pipeline writes one continuous transcript. Values
above 100 MiB require a Lemonade Server with a correspondingly increased
request limit and may otherwise produce HTTP 413 errors.

## Qwen3-ASR 1.7B GPU alternative

`qwen3_asr_lemonade` is an opt-in AMD GPU backend. Lemonade runs the fixed
`unslothai/Qwen3-ASR-1.7B-GGUF:Q8_0` checkpoint through llama.cpp Vulkan. The
project-managed ROCm Python environment then runs
`Qwen/Qwen3-ForcedAligner-0.6B-hf` to produce timestamps for speaker assignment
and subtitles. Qwen does not perform diarization; pyannote remains the following
pipeline stage.

There is no CPU mode or silent fallback. Install AMD HIP and start Lemonade Server,
then run:

```powershell
uv run meeting-notes asr setup --backend qwen3_asr_lemonade
uv run meeting-notes asr status
```

Setup reuses a matching Lemonade Model Manager download or pulls it automatically,
loads it with `llamacpp_backend: vulkan`, provisions the aligner under the project
cache, and exercises both components. It reports approximately 2.35 GiB of
Lemonade-owned GGUF storage, 1.72 GiB of project-local aligner storage, and any
temporary ROCm staging requirement before proceeding. Confirmation defaults to
yes. Add `--activate` to select Qwen; otherwise Whisper/NPU remains active.

The removed native `qwen3_asr` backend is not accepted as an alias. Successful
setup removes only its obsolete project-local 1.7B Transformers weights, reclaiming
approximately 3.81 GiB, while retaining the forced aligner and shared ROCm runtime.

Vulkan is the only supported Lemonade backend for Qwen transcription because it
matches Lemonade's AMD preference and passed the project's local 30-second and
four-minute ASR checks. The forced aligner and optional pyannote acceleration
still use the project-local Python ROCm runtime. `runtime.device: rocm` therefore
identifies that mandatory Python runtime; it does not select a Lemonade ROCm
backend.

Qwen language behavior is independent of the configured Korean default. Set an
explicit dominant language using either its code or English name, for example:

```yaml
asr:
  language: ja  # Japanese
```

Use `language: auto` to let Qwen detect one language independently for every ASR
chunk. This is not sentence-level or speaker-level language detection, so rapid
code-switching within a chunk remains a model limitation. Qwen3-ASR recognizes
30 languages, but its forced aligner currently timestamps only `zh`, `en`, `yue`,
`fr`, `de`, `it`, `ja`, `ko`, `pt`, `ru`, and `es`. Meeting-notes accepts those
11 explicit languages because timestamps are required for subtitles and speaker
assignment. In auto mode, an unsupported detected language produces an actionable
error and suggests using Whisper instead of silently returning untimestamped text.

Controlled and longer-recording Qwen/Whisper measurements, including the
benchmark command and accuracy caveats, now live in
[Performance measurements](performance.md).

## whisper.cpp Setup

CPU installs use SHA-256-verified upstream release archives. Vulkan installs are
native source builds because upstream does not publish Windows/Linux Vulkan binaries.
Both paths pin whisper.cpp `v1.9.6` (prebuilt binaries from upstream release `b5907`).

```bash
uv run meeting-notes runtime install --device cpu --config meeting-notes.yaml
uv run meeting-notes runtime install --device vulkan --config meeting-notes.yaml
uv run meeting-notes models download large-v3 --yes --config meeting-notes.yaml
uv run meeting-notes doctor --config meeting-notes.yaml
uv run meeting-notes doctor --config meeting-notes.yaml --smoke-test
```

Windows Vulkan requires Git, CMake, Visual Studio C++ Build Tools, and Vulkan SDK
tooling. Linux requires Git, CMake, a C++ toolchain, and Vulkan development packages.
The app diagnoses these prerequisites but does not install system-wide developer tools.

Managed assets live under the active configuration's `project.cache_dir` on every
platform. Failed downloads do not replace verified assets; Vulkan build logs are
retained beside the project-local runtime directory. The former per-user cache is
read only by `meeting-notes cache status/migrate` for one-way legacy migration.

**Build scripts and Docker**

If you need a custom build (e.g., for specific GPU support):

```bash
# Using Docker (builds inside container, copies binary out)
docker build -t whisper-builder docker/whisper-cpp
docker run --rm -v "$(pwd)/bin:/out" whisper-builder

# Or native build scripts
scripts/build-whisper-cpp.sh    # Linux/macOS
scripts/build-whisper-cpp.ps1   # Windows
```

**Alternative: openai-whisper (Python)**

```bash
uv sync --locked --extra whisper-openai
# Then set asr_backend: openai_whisper in config
```
