"""Read-only dependency and storage checks for planned pipeline stages."""

from __future__ import annotations

import math
import re
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

from meeting_notes.errors import JobError
from meeting_notes.subprocess_utils import run_command

if TYPE_CHECKING:
    from meeting_notes.config import DiarizationConfig, MeetingNotesConfig, SummarizationConfig


def _check_diarization(options: DiarizationConfig) -> None:
    if options.backend != "pyannote":
        raise JobError(f"Unsupported diarization backend '{options.backend}'. Select pyannote.")

    model = Path(options.model_path) if options.model_path else None
    if model and not (model / "config.yaml").is_file():
        raise JobError(
            f"Missing diarization model config.yaml in {model}. "
            "Run `meeting-notes diarization setup`."
        )

    if options.device == "rocm-hybrid":
        from meeting_notes.diarization.acceleration import RocmRuntimeError, validate_runtime

        # The managed worker has its own pyannote installation and requires a local model.
        setup = "Run `meeting-notes diarization setup --acceleration rocm-hybrid`."
        if not model or not options.rocm_gpu_runtime_path:
            raise JobError(f"ROCm hybrid requires a local model and managed runtime. {setup}")
        try:
            validate_runtime(Path(options.rocm_gpu_runtime_path))
        except RocmRuntimeError as error:
            raise JobError(f"ROCm runtime unavailable: {error} {setup}") from error
        return

    try:
        version("pyannote.audio")
        version("torch")
    except PackageNotFoundError as error:
        raise JobError(f"{error}. Run `uv sync --extra diarization`.") from error

    if not model:
        from meeting_notes.diarization.setup import resolve_hf_token

        token, _ = resolve_hf_token(options.token_env)
        if not token:
            raise JobError(
                f"No local diarization model or Hugging Face login. Set {options.token_env} "
                "after accepting model access terms or run `meeting-notes diarization setup`."
            )


def _check_summarization(options: SummarizationConfig, *, local_only: bool) -> None:
    backend = options.backend
    if local_only and backend in {"codex", "codex_cli", "opencode", "mimo", "claude"}:
        raise JobError(f"Summarization adapter '{backend}' is not allowed with --local-only.")

    from meeting_notes.summarization.adapters import (
        LemonadeAdapter,
        configured_adapter_options,
        get_adapter,
    )

    adapter = get_adapter(backend, **configured_adapter_options(options))
    if not adapter.is_available():
        if isinstance(adapter, LemonadeAdapter):
            raise JobError(f"Start Lemonade Server at {adapter.base_url} for summarization.")
        raise JobError(f"Summarization adapter '{backend}' unavailable. Check command and PATH.")

    if backend in {"codex", "codex_cli"}:
        executable = options.codex.executable
        result = run_command([executable, "login", "status"], timeout=5.0, label="codex-login")
        if not result.success:
            raise JobError(f"Codex is not authenticated. Run `{executable} login`.")
    elif isinstance(adapter, LemonadeAdapter):
        info = adapter.model_info()
        if not info or not info.get("downloaded"):
            raise JobError(
                f"Lemonade model '{adapter.model_id}' is not installed. "
                "Run `meeting-notes configure --provision --yes`."
            )
    elif backend == "local_command":
        # Check the launcher without executing an arbitrary user script or command.
        command = options.local_command
        if command.execution == "direct":
            executable = command.command[0]
        else:
            executable = "powershell.exe" if command.execution == "powershell" else "bash"
        if not shutil.which(executable):
            raise JobError(f"Local summarization command '{executable}' not found. Check PATH.")


def check_dependencies(config: MeetingNotesConfig, stages: list[str], *, local_only: bool) -> None:
    """Probe only enabled stages that will run, without provisioning or loading models."""
    try:
        if "diarize" in stages and config.diarization.enabled:
            _check_diarization(config.diarization)
        if "summarize" in stages and config.summarization.enabled:
            _check_summarization(config.summarization, local_only=local_only)
    except (OSError, RuntimeError, ValueError) as error:
        raise JobError(f"Dependency check failed: {error}") from error


def _require_space(target: Path, required: int) -> None:
    free = shutil.disk_usage(target).free
    if free < required:
        raise JobError(
            f"Insufficient disk space on {target}: estimated {required:,} bytes required, "
            f"{free:,} bytes free. Free space or choose a different destination."
        )


def check_disk_space(
    config: MeetingNotesConfig,
    source: Path,
    job_dir: Path,
    stages: list[str],
    *,
    duration_seconds: float,
    copy_to_input: bool = False,
) -> None:
    """Estimate additional job storage before writing any recording or normalized audio."""
    if not stages:
        return
    required = 0
    if "prepare" in stages:
        audio = config.audio
        width = re.fullmatch(r"pcm_[suf](8|16|24|32|64)(?:le|be)?", audio.output_codec)
        bytes_per_sample = int(width[1]) // 8 if width else 2
        samples = math.ceil(duration_seconds * audio.output_sample_rate)
        required = 44 + samples * audio.output_channels * bytes_per_sample

    try:
        stored = job_dir / "source" / source.name
        copy_source = config.project.copy_source_into_job and not stored.exists()
        source_size = source.stat().st_size if copy_source else 0
        required += source_size

        recording = 0
        if (
            "finalize" in stages
            and config.naming.recording_mode not in {"none", "in_place"}
            and (copy_source or stored.is_file())
        ):
            recording = source_size if copy_source else stored.stat().st_size
            required += recording
        if not required:
            return

        # A new job (and even the configured data directory) may not exist yet.
        target = job_dir.absolute()
        while not target.exists() and target != target.parent:
            target = target.parent
        if copy_to_input and recording:
            if source.parent.stat().st_dev == target.stat().st_dev:
                required += recording
            else:
                _require_space(source.parent, recording)
        _require_space(target, required)
    except OSError as error:
        raise JobError(f"Cannot estimate disk space for {job_dir}: {error}") from error
