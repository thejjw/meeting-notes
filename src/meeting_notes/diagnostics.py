"""Environment diagnostics, configuration readiness, and resource estimates."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from meeting_notes.config import MeetingNotesConfig, load_config
from meeting_notes.errors import ConfigNotFoundError, ConfigValidationError
from meeting_notes.resources import (
    SystemDiagnostics,
    check_model_fit,
    detect_system,
    format_diagnostics_table,
    get_resource_estimate,
)
from meeting_notes.storage import project_cache_root

console = Console(stderr=True)


def config_status_cmd(config_path: str | None = None) -> None:
    """Show configuration status."""
    from meeting_notes.config import DEFAULT_CONFIG_PATH, resolve_config_path

    path = resolve_config_path(config_path)
    if path:
        console.print(f"[green]Config found: {path}[/green]")
        try:
            config = load_config(config_path)
            console.print(f"  Profile: {config.setup.profile}")
            console.print(f"  Backend: {config.runtime.asr_backend}")
            console.print(f"  Device: {config.runtime.device}")
            console.print(f"  Model: {config.asr.model}")
            console.print(f"  Diarization device: {config.diarization.device}")
            checks: dict[str, object] = {}
            _add_diarization_checks(checks, config)
            rocm = checks.get("rocm_probe")
            if isinstance(rocm, dict):
                console.print(f"  Diarization ROCm: {rocm.get('state')} ({rocm.get('detail')})")
            for line in diarization_recommendations(config, checks):
                console.print(line)
        except (ConfigNotFoundError, ConfigValidationError) as e:
            console.print(f"Config invalid: {e}", style="yellow", markup=False)
    else:
        console.print("[yellow]No configuration found.[/yellow]")
        console.print(f"Expected at: {DEFAULT_CONFIG_PATH}")


def _configured_checks(config_path: str | None) -> dict[str, object]:
    checks: dict[str, object] = {"configured": False}
    try:
        config = load_config(config_path)
    except (ConfigNotFoundError, ConfigValidationError) as exc:
        checks["config_error"] = str(exc)
        return checks

    checks.update(
        configured=True,
        asr_backend=config.runtime.asr_backend,
        device=config.runtime.device,
        model_name=config.asr.model,
        diarization_enabled=config.diarization.enabled,
        latest_transcript=_latest_transcript_metadata(config),
    )
    if config.runtime.asr_backend in {"lemonade", "qwen3_asr_lemonade"}:
        _add_server_checks(checks, config)
    else:
        _add_local_checks(checks, config)
    _add_diarization_checks(checks, config)
    return checks


def _add_server_checks(checks: dict[str, object], config: MeetingNotesConfig) -> None:
    from meeting_notes.asr.registry import get_configured_backend

    readiness = get_configured_backend(config).check_readiness()
    checks.update(
        runtime_ready=readiness.available,
        runtime_detail=readiness.detail,
        server_url=readiness.metadata.get("base_url"),
        server_version=readiness.version,
        actual_device=readiness.device,
    )
    if config.runtime.asr_backend == "lemonade":
        checks.update(
            lemonade_model_id=readiness.metadata.get("model_id"),
            model_downloaded=readiness.metadata.get("downloaded", False),
            model_loaded=readiness.metadata.get("loaded", False),
        )
    else:
        qwen = config.asr.backend_options.qwen3_asr_lemonade
        checks.update(
            model_name=qwen.model_id,
            checkpoint=qwen.checkpoint,
            aligner_model=qwen.aligner_model_id,
        )


def _add_local_checks(checks: dict[str, object], config: MeetingNotesConfig) -> None:
    from meeting_notes.models import verify_model
    from meeting_notes.runtime import find_manifest_for_executable

    executable = Path(config.runtime.whisper_cpp_path)
    if not executable.is_absolute():
        executable = Path(shutil.which(config.runtime.whisper_cpp_path) or executable)
    cache_dir = project_cache_root(config)
    manifest = (
        find_manifest_for_executable(executable, cache_dir=cache_dir)
        if executable.exists()
        else None
    )
    executable_runnable = False
    if executable.is_file() and config.runtime.asr_backend == "whisper_cpp":
        try:
            check = subprocess.run(
                [str(executable), "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=10,
            )
            executable_runnable = check.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            executable_runnable = False
    model = Path(config.asr.model_path) if config.asr.model_path else None
    model_valid, model_detail = (
        verify_model(config.asr.model, model) if model else (False, "model_path is not configured")
    )
    checks.update(
        {
            "executable": str(executable),
            "executable_exists": executable.is_file(),
            "executable_runnable": executable_runnable,
            "manifest": manifest,
            "manifest_backend_matches": bool(
                manifest and manifest.get("backend") == config.runtime.device
            ),
            "model": str(model) if model else None,
            "model_verified": model_valid,
            "model_detail": model_detail,
        }
    )


def _add_diarization_checks(
    checks: dict[str, object],
    config: MeetingNotesConfig,
) -> None:
    from meeting_notes.diarization.acceleration import (
        diarization_cache_root,
        probe_rocm,
    )
    from meeting_notes.diarization.setup import resolve_hf_token

    token, token_source = resolve_hf_token(config.diarization.token_env)
    model_path = Path(config.diarization.model_path) if config.diarization.model_path else None
    try:
        from importlib.metadata import version

        pyannote_version = version("pyannote.audio")
        pyannote_installed = True
    except Exception:
        pyannote_installed = False
        pyannote_version = None
    rocm = probe_rocm(config)
    checks.update(
        {
            "diarization_device": config.diarization.device,
            "diarization_model": config.diarization.model,
            "diarization_model_path": str(model_path) if model_path else None,
            "local_diarization_model_ready": bool(model_path and model_path.exists()),
            "token_env": config.diarization.token_env,
            "pyannote_installed": pyannote_installed,
            "pyannote_version": pyannote_version,
            "hf_token_ready": bool(token),
            "hf_token_source": token_source,
            "diarization_cache_root": str(diarization_cache_root(config)),
            "rocm_gpu_runtime_path": config.diarization.rocm_gpu_runtime_path,
            "rocm_probe": rocm.to_dict(),
        }
    )


def _latest_transcript_metadata(config: MeetingNotesConfig) -> dict[str, object] | None:
    """Return provenance recorded in the newest rendered raw transcript."""
    meetings_dir = Path(config.project.data_dir) / "meetings"
    if not meetings_dir.exists():
        return None
    candidates = list(meetings_dir.glob("*/asr/transcript.raw.json"))
    if not candidates:
        return None
    latest = max(candidates, key=lambda path: path.stat().st_mtime)
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return None
    return {
        "path": str(latest.resolve()),
        "backend": metadata.get("backend"),
        "model": metadata.get("model"),
        "device": metadata.get("device"),
        "language": metadata.get("language"),
        "duration": metadata.get("duration"),
    }


def diarization_recommendations(
    config: MeetingNotesConfig,
    checks: dict[str, object],
) -> list[str]:
    """Return exact setup steps for the selected pyannote backend."""
    if not config.diarization.enabled:
        return []
    lines: list[str] = []
    if not checks.get("pyannote_installed"):
        lines.extend(
            [
                "  Install the optional diarization dependencies into this uv project:",
                "    uv sync --extra diarization",
            ]
        )
    if not checks.get("hf_token_ready") and not checks.get("local_diarization_model_ready"):
        lines.extend(
            [
                "  Run the guided browser login, model-consent, and download flow:",
                "    uv run meeting-notes diarization setup",
                "  Hugging Face requires you to accept gated-model conditions in your browser;",
                "  meeting-notes cannot accept them on your behalf.",
            ]
        )
    rocm = checks.get("rocm_probe")
    rocm_state = rocm.get("state") if isinstance(rocm, dict) else None
    if config.diarization.device == "cpu" and rocm_state in {"eligible", "ready"}:
        lines.extend(
            [
                "  Optional AMD GPU embedding acceleration is available (CPU remains default):",
                "    uv run meeting-notes diarization setup --acceleration rocm-hybrid",
            ]
        )
    elif config.diarization.device == "rocm-hybrid" and rocm_state != "ready":
        lines.extend(
            [
                "  The configured ROCm hybrid runtime is not ready:",
                "    uv run meeting-notes diarization setup --acceleration rocm-hybrid",
            ]
        )
    if lines:
        lines.extend(
            [
                "  Verify, then resume without retranscribing:",
                "    uv run meeting-notes doctor",
                '    uv run meeting-notes process "<audio-file>" --from diarize',
            ]
        )
    return lines


def _generate_silence(ffmpeg: str, wav: Path, duration: str) -> str | None:
    """Return an error if FFmpeg cannot prepare the backend's test audio."""
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            duration,
            "-c:a",
            "pcm_s16le",
            "-y",
            str(wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return f"FFmpeg failed: {result.stderr.strip()}" if result.returncode else None


def _run_smoke_test(config_path: str | None) -> dict[str, object]:
    config = load_config(config_path)
    if config.runtime.asr_backend in {"lemonade", "qwen3_asr_lemonade"}:
        from meeting_notes.asr.registry import get_configured_backend

        configured = get_configured_backend(config)
        readiness = configured.check_readiness()
        if not readiness.available:
            return {"success": False, "detail": readiness.detail}
        ffmpeg = config.runtime.ffmpeg_path
        with tempfile.TemporaryDirectory(prefix="meeting-notes-smoke-") as temp:
            wav = Path(temp) / "silence.wav"
            if error_detail := _generate_silence(ffmpeg, wav, "1.0"):
                return {"success": False, "detail": error_detail}
            try:
                configured.backend.transcribe(wav, **configured.transcribe_kwargs)
            except (RuntimeError, ValueError) as error:
                return {"success": False, "detail": str(error)}
            return {
                "success": True,
                "detail": (
                    f"{config.runtime.asr_backend} transcription succeeded "
                    f"on {config.runtime.device}"
                ),
            }
    executable = Path(config.runtime.whisper_cpp_path)
    model = Path(config.asr.model_path or "")
    if not executable.is_file():
        return {"success": False, "detail": f"configured executable missing: {executable}"}
    if not model.is_file():
        return {"success": False, "detail": f"configured model missing: {model}"}
    ffmpeg = config.runtime.ffmpeg_path
    with tempfile.TemporaryDirectory(prefix="meeting-notes-smoke-") as temp:
        wav = Path(temp) / "silence.wav"
        if error_detail := _generate_silence(ffmpeg, wav, "0.25"):
            return {"success": False, "detail": error_detail}
        command = [
            str(executable),
            "-m",
            str(model),
            "-f",
            str(wav),
            "--no-prints",
        ]
        if config.runtime.device == "cpu":
            command.append("--no-gpu")
        else:
            command.extend(
                [
                    "--device",
                    config.asr.backend_options.whisper_cpp.gpu_device or "0",
                ]
            )
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=300)
        output = f"{result.stdout}\n{result.stderr}"
        vulkan_seen = any(
            marker in output.lower() for marker in ("vulkan", "ggml_vk", "vk_instance")
        )
        success = result.returncode == 0 and (config.runtime.device != "vulkan" or vulkan_seen)
        detail = "model loaded successfully"
        if config.runtime.device == "vulkan" and not vulkan_seen:
            detail = "whisper.cpp output did not confirm Vulkan initialization"
        elif result.returncode:
            detail = f"whisper.cpp exited {result.returncode}: {result.stderr[-500:]}"
        return {"success": success, "vulkan_initialized": vulkan_seen, "detail": detail}


def _print_configured_asr(configured: dict[str, object]) -> None:
    if configured["asr_backend"] == "lemonade":
        ready = bool(configured["runtime_ready"])
        style = "green" if ready else "red"
        console.print("  ASR backend: [bold]lemonade[/bold]")
        console.print(f"  Server URL: {configured['server_url']}")
        console.print(f"  Server version: {configured['server_version'] or 'unknown'}")
        console.print(f"  Model: {configured['lemonade_model_id']}")
        console.print(f"  Downloaded: {'yes' if configured['model_downloaded'] else 'no'}")
        console.print(f"  Loaded: {'yes' if configured['model_loaded'] else 'no'}")
        console.print(f"  Device: {configured['actual_device'] or configured['device']}")
        console.print(f"  Status: [{style}]{configured['runtime_detail']}[/{style}]")
        return

    if configured["asr_backend"] == "qwen3_asr_lemonade":
        ready = bool(configured["runtime_ready"])
        style = "green" if ready else "red"
        console.print("  ASR backend: [bold]qwen3_asr_lemonade[/bold]")
        console.print(f"  Server URL: {configured['server_url']}")
        console.print(f"  Model: {configured['model_name']}")
        console.print(f"  Checkpoint: {configured['checkpoint']}")
        console.print(f"  Forced aligner: {configured['aligner_model']}")
        console.print(f"  Device: {configured['actual_device'] or configured['device']}")
        console.print(f"  Status: [{style}]{configured['runtime_detail']}[/{style}]")
        return

    exe_style = "green" if configured["executable_exists"] else "red"
    model_style = "green" if configured["model_verified"] else "red"
    runnable_style = "green" if configured["executable_runnable"] else "red"
    console.print(f"  ASR backend: [bold]{configured['asr_backend']}[/bold]")
    console.print(
        f"  Configured runtime: [{runnable_style}]"
        f"{'ready' if configured['executable_runnable'] else 'not runnable'}"
        f"[/{runnable_style}]"
    )
    console.print(f"  Executable: [{exe_style}]{configured['executable']}[/{exe_style}]")
    if configured["manifest"] is None:
        console.print("  [yellow]Manifest: user-supplied/unmanaged executable[/yellow]")
    elif not configured["manifest_backend_matches"]:
        console.print("  [red]Manifest backend does not match configured device.[/red]")
    else:
        runtime_manifest = configured["manifest"]
        assert isinstance(runtime_manifest, dict)
        console.print(
            "  Managed runtime: "
            f"whisper.cpp {runtime_manifest.get('version', 'unknown')} / "
            f"{runtime_manifest.get('backend', 'unknown')} / "
            f"{runtime_manifest.get('platform', 'unknown')}-"
            f"{runtime_manifest.get('architecture', 'unknown')}"
        )
        console.print(f"  Source revision: {runtime_manifest.get('source_revision', 'unknown')}")
        if runtime_manifest.get("checksum"):
            console.print(f"  Archive SHA-256: {runtime_manifest['checksum']}")
    console.print(
        f"  Model: [{model_style}]{configured['model_name']} — "
        f"{configured['model_detail']}[/{model_style}]"
    )
    console.print(f"  Model path: {configured['model']}")


def run_doctor(
    output_json: bool = False,
    config_path: str | None = None,
    smoke_test: bool = False,
) -> None:
    """Run environment diagnostics."""
    diag = detect_system()

    configured = _configured_checks(config_path)
    smoke = _run_smoke_test(config_path) if smoke_test else None
    if output_json:
        payload = _diagnostics_to_dict(diag)
        payload["configuration"] = configured
        if smoke is not None:
            payload["smoke_test"] = smoke
        typer.echo(json.dumps(payload, indent=2))
    else:
        console.print(format_diagnostics_table(diag))
        console.print()
        console.print("[bold]Configured runtime[/bold]\n")
        if not configured["configured"]:
            console.print(f"  [yellow]{configured.get('config_error')}[/yellow]")
        else:
            _print_configured_asr(configured)
            latest = configured.get("latest_transcript")
            if isinstance(latest, dict):
                console.print(
                    "  Latest transcript recorded: "
                    f"{latest.get('backend')} / {latest.get('model')} / "
                    f"{latest.get('device')} ({latest.get('language')})"
                )
                console.print(f"  Transcript evidence: {latest.get('path')}")
            if configured["diarization_enabled"]:
                ready = configured["pyannote_installed"] and (
                    configured["hf_token_ready"] or configured["local_diarization_model_ready"]
                )
                rocm_check = configured.get("rocm_probe")
                if configured.get("diarization_device") == "rocm-hybrid":
                    ready = bool(
                        ready
                        and isinstance(rocm_check, dict)
                        and rocm_check.get("state") == "ready"
                    )
                console.print(
                    f"  Diarization: "
                    f"{'[green]ready[/green]' if ready else '[yellow]not ready[/yellow]'}"
                )
                console.print(f"    Device: {configured['diarization_device']}")
                dependency = (
                    f"installed ({configured['pyannote_version']})"
                    if configured["pyannote_installed"]
                    else "missing"
                )
                token_status = (
                    f"ready ({configured['hf_token_source']})"
                    if configured["hf_token_ready"]
                    else "missing"
                )
                console.print(f"    pyannote.audio: {dependency}")
                console.print(
                    f"    Hugging Face authentication: {token_status} "
                    "(token value is never displayed)"
                )
                if configured["diarization_model_path"]:
                    local_status = (
                        "ready" if configured["local_diarization_model_ready"] else "missing"
                    )
                    console.print(
                        f"    Local model: {local_status} ({configured['diarization_model_path']})"
                    )
                rocm = configured.get("rocm_probe")
                if isinstance(rocm, dict):
                    console.print(f"    ROCm hybrid: {rocm.get('state')} ({rocm.get('detail')})")
                    if rocm.get("runtime_path"):
                        console.print(f"    ROCm runtime: {rocm.get('runtime_path')}")
        if smoke is not None:
            style = "green" if smoke["success"] else "red"
            console.print(f"\n  Smoke test: [{style}]{smoke['detail']}[/{style}]")

        # Compatibility recommendations
        console.print("[bold]Recommendations[/bold]\n")
        if not diag.tools.ffmpeg_available:
            console.print("  [yellow]Install FFmpeg: https://ffmpeg.org/download.html[/yellow]")
        configured_runtime_ready = bool(
            configured.get("configured")
            and configured.get("asr_backend") == "whisper_cpp"
            and configured.get("executable_runnable")
        )
        lemonade_selected = configured.get("asr_backend") in {
            "lemonade",
            "qwen3_asr_lemonade",
        }
        if (
            not lemonade_selected
            and not diag.tools.whisper_cpp_available
            and not configured_runtime_ready
        ):
            console.print(
                "  [yellow]Install whisper.cpp or build from source: https://github.com/ggerganov/whisper.cpp[/yellow]"
            )
        elif (
            not lemonade_selected
            and not diag.tools.whisper_cpp_available
            and configured_runtime_ready
        ):
            console.print(
                "  [green]No PATH installation is needed; the configured managed "
                "whisper.cpp runtime is ready.[/green]"
            )
        if configured.get("configured"):
            config = load_config(config_path)
            for line in diarization_recommendations(config, configured):
                console.print(line)
        if not diag.tools.codex_available:
            console.print("  [dim]Codex CLI not installed: https://github.com/openai/codex[/dim]")
        if not diag.tools.claude_available:
            console.print("  [dim]Claude Code not installed: https://code.claude.com/docs[/dim]")
        if not diag.gpu.available and not lemonade_selected:
            console.print("  [dim]No GPU acceleration detected. Using CPU mode.[/dim]")


def _diagnostics_to_dict(diag: SystemDiagnostics) -> dict:
    """Convert diagnostics to serializable dict."""
    return {
        "os": diag.os_name,
        "os_version": diag.os_version,
        "architecture": diag.architecture,
        "python_version": diag.python_version,
        "is_wsl": diag.is_wsl,
        "cpu": {
            "model": diag.cpu.model_name,
            "physical_cores": diag.cpu.physical_cores,
            "logical_cores": diag.cpu.logical_cores,
        },
        "memory": {
            "total_ram_gb": diag.memory.total_ram_gb,
            "available_ram_gb": diag.memory.available_ram_gb,
            "is_unified_memory": diag.memory.is_unified_memory,
        },
        "gpu": {
            "available": diag.gpu.available,
            "backend": diag.gpu.backend,
            "device_name": diag.gpu.device_name,
            "vram_gb": diag.gpu.vram_gb,
            "cuda_available": diag.gpu.cuda_available,
            "vulkan_devices": diag.gpu.vulkan_devices,
            "rocm_architectures": diag.gpu.rocm_architectures,
        },
        "tools": {
            "ffmpeg": {
                "available": diag.tools.ffmpeg_available,
                "version": diag.tools.ffmpeg_version,
            },
            "ffprobe": {
                "available": diag.tools.ffprobe_available,
                "version": diag.tools.ffprobe_version,
            },
            "whisper_cpp": {
                "available": diag.tools.whisper_cpp_available,
                "version": diag.tools.whisper_cpp_version,
            },
            "codex": {"available": diag.tools.codex_available, "version": diag.tools.codex_version},
            "claude": {
                "available": diag.tools.claude_available,
                "version": diag.tools.claude_version,
            },
        },
    }


def run_resources_show(model: str | None = None, device: str | None = None) -> None:
    """Show resource estimates."""
    diag = detect_system()
    console.print(format_diagnostics_table(diag))
    console.print()

    models = (
        ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"] if not model else [model]
    )

    table = Table(title="Resource Estimates (whisper.cpp)")
    table.add_column("Model", style="cyan")
    table.add_column("Disk", justify="right")
    table.add_column("RAM", justify="right")
    table.add_column("Rec. Free RAM", justify="right")
    table.add_column("Fit", justify="center")

    for m in models:
        est = get_resource_estimate(m, "whisper_cpp")
        if est:
            fit_status, _ = check_model_fit(est, diag)
            fit_style = (
                "green"
                if fit_status == "available"
                else ("yellow" if "warning" in fit_status else "red")
            )
            table.add_row(
                m,
                f"{est.disk_size_mib} MiB",
                f"{est.reference_memory_mb} MB",
                f"{est.recommended_free_ram_gb:.1f} GB",
                f"[{fit_style}]{fit_status}[/{fit_style}]",
            )
        else:
            table.add_row(m, "?", "?", "?", "[dim]unknown[/dim]")

    console.print(table)
