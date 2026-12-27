"""Provision and inspect transcription runtimes, models, and caches."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from meeting_notes.artifacts import WHISPER_CPP_VERSION
from meeting_notes.config import MeetingNotesConfig, load_config, save_config
from meeting_notes.errors import ConfigNotFoundError, ConfigValidationError
from meeting_notes.resources import get_resource_estimate
from meeting_notes.storage import project_cache_root

console = Console(stderr=True)


def run_models_list() -> None:
    """List available models."""
    console.print("[bold]Available Whisper models[/bold]\n")
    for name in ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]:
        est = get_resource_estimate(name, "whisper_cpp")
        if est:
            console.print(
                f"  {name:20s}  {est.disk_size_mib:>6} MiB  ~{est.reference_memory_mb} MB RAM"
            )
        else:
            console.print(f"  {name:20s}  [dim]metadata unknown[/dim]")


def _target_config_path(config_path: str | None) -> Path:
    from meeting_notes.config import resolve_config_path

    resolved = resolve_config_path(config_path)
    if resolved is None:
        raise ConfigNotFoundError(
            "No configuration found. Run 'meeting-notes configure --accept-defaults' first."
        )
    return resolved


def install_whisper_runtime(
    config: MeetingNotesConfig, version: str = WHISPER_CPP_VERSION
) -> Path:
    """Install the selected whisper.cpp runtime and record its executable."""
    from meeting_notes.runtime import install_cpu, install_cuda, install_vulkan

    if config.runtime.device not in {"cpu", "vulkan", "cuda"}:
        raise RuntimeError(
            f"Managed whisper.cpp supports cpu, vulkan, or cuda, not '{config.runtime.device}'."
        )
    cache_dir = project_cache_root(config)
    if config.runtime.device == "vulkan":
        executable = install_vulkan(version, cache_dir=cache_dir)
    elif config.runtime.device == "cuda":
        executable = install_cuda(version, cache_dir=cache_dir)
    else:
        executable = install_cpu(version, cache_dir=cache_dir)
    config.runtime.whisper_cpp_path = str(executable.resolve())
    return executable


def install_whisper_model(
    config: MeetingNotesConfig, *, yes: bool, interactive: bool = False
) -> Path:
    """Download the configured GGML model and record its verified path."""
    from meeting_notes.artifacts import MODEL_ARTIFACTS
    from meeting_notes.models import download_model

    metadata = MODEL_ARTIFACTS.get(config.asr.model)
    if metadata is None:
        raise RuntimeError(f"No managed GGML artifact for model '{config.asr.model}'.")
    threshold = config.resources.large_download_confirmation_mib * 1024 * 1024
    is_large = int(metadata["size"]) >= threshold
    if is_large and not yes:
        if interactive and typer.confirm(
            f"{config.asr.model} is {int(metadata['size']) / 1024**3:.1f} GiB. Download it?",
            default=False,
        ):
            pass
        else:
            raise RuntimeError(
                f"{config.asr.model} is a large download; rerun with --yes to confirm."
            )
    path = download_model(config.asr.model, cache_dir=project_cache_root(config))
    config.asr.model_path = str(path.resolve())
    config.asr.model_cache_dir = str(path.parent.resolve())
    return path


def install_lemonade_asr(
    config: MeetingNotesConfig,
    *,
    yes: bool,
    interactive: bool = False,
) -> str:
    """Install and load the configured model through a running Lemonade server."""
    from meeting_notes.asr.lemonade import LemonadeASRBackend

    options = config.asr.backend_options.lemonade
    backend = LemonadeASRBackend(
        base_url=options.base_url,
        model_id=options.model_id,
        api_key_env=options.api_key_env,
        expected_device=config.runtime.device,
        connect_timeout_seconds=options.connect_timeout_seconds,
        provisioning_timeout_seconds=options.provisioning_timeout_seconds,
        transcription_timeout_seconds=options.transcription_timeout_seconds,
    )
    if not backend.is_available():
        raise RuntimeError(
            f"Lemonade Server is not reachable at {options.base_url}. "
            "Start Lemonade Server manually, verify it with 'lemonade status', then retry."
        )
    info = backend.model_info(show_all=True)
    if info is None:
        raise RuntimeError(
            f"Lemonade model '{options.model_id}' is not registered in the server catalogue."
        )
    if not info.get("downloaded"):
        size_gb = float(info.get("size") or 0.0)
        threshold_gb = config.resources.large_download_confirmation_mib / 1024
        if size_gb >= threshold_gb and not yes:
            if interactive and typer.confirm(
                f"{options.model_id} is approximately {size_gb:.1f} GiB. Download it?",
                default=False,
            ):
                pass
            else:
                raise RuntimeError(
                    f"{options.model_id} is a large download; rerun with --yes to confirm."
                )

        last_bucket = -1

        def report_progress(event: dict[str, object]) -> None:
            nonlocal last_bucket
            percent = int(float(event.get("percent") or 0))
            bucket = percent // 10
            if bucket != last_bucket or event.get("event") == "complete":
                last_bucket = bucket
                console.print(f"  Lemonade model download: {percent}%")

        backend.pull_model(progress=report_progress)
    readiness = backend.load_model()
    config.asr.model_path = None
    console.print(
        f"[green]Lemonade model ready: {options.model_id} / "
        f"{readiness.device} / server {readiness.version}[/green]"
    )
    return options.model_id


def install_lemonade_summarizer(
    config: MeetingNotesConfig,
    *,
    yes: bool,
    interactive: bool = False,
) -> str:
    """Download the configured local LLM through an already-running server."""
    from meeting_notes.summarization.adapters import LemonadeAdapter

    options = config.summarization.lemonade
    adapter = LemonadeAdapter(
        base_url=options.base_url,
        model_id=options.model_id,
        api_key_env=options.api_key_env,
        connect_timeout_seconds=options.connect_timeout_seconds,
        request_timeout_seconds=options.request_timeout_seconds,
        provisioning_timeout_seconds=options.provisioning_timeout_seconds,
        max_completion_tokens=options.max_completion_tokens,
    )
    if not adapter.is_available():
        raise RuntimeError(
            f"Lemonade Server is not reachable at {options.base_url}. "
            "Start Lemonade Server manually, verify it with 'lemonade status', then retry."
        )
    info = adapter.model_info()
    if info is None:
        raise RuntimeError(
            f"Lemonade model '{options.model_id}' is not registered in the server catalogue."
        )
    if not info.get("downloaded"):
        size_gb = float(info.get("size") or 0.0)
        threshold_gb = config.resources.large_download_confirmation_mib / 1024
        requires_confirmation = size_gb >= threshold_gb and not yes
        confirmed = not requires_confirmation or (
            interactive
            and typer.confirm(
                f"{options.model_id} is approximately {size_gb:.1f} GiB. Download it?",
                default=False,
            )
        )
        if not confirmed:
            raise RuntimeError(f"{options.model_id} is a large download; confirmation is required.")
        adapter.pull_model()
    adapter.ensure_model_ready()
    console.print(f"[green]Lemonade summarization model ready: {options.model_id}[/green]")
    return options.model_id


def provision_config(config: MeetingNotesConfig, *, yes: bool) -> None:
    """Install the assets required by non-interactive setup."""
    if config.runtime.asr_backend == "lemonade":
        install_lemonade_asr(config, yes=yes)
    else:
        install_whisper_runtime(config)
        install_whisper_model(config, yes=yes)
    if config.summarization.enabled and config.summarization.backend == "lemonade":
        install_lemonade_summarizer(config, yes=yes)


def print_provisioning_commands(config: MeetingNotesConfig, target: Path) -> None:
    """Show commands for assets the user chose not to install yet."""
    console.print("\n[bold]Provisioning still required[/bold]")
    if config.runtime.asr_backend == "lemonade":
        options = config.asr.backend_options.lemonade
        console.print(f"  Start Lemonade Server manually at: {options.base_url}")
        console.print("  Verify the server: lemonade status")
        console.print(
            f"  meeting-notes models download {config.asr.model} "
            f'--backend lemonade --config "{target}" --yes'
        )
    else:
        console.print(
            f'  meeting-notes runtime install --device {config.runtime.device} --config "{target}"'
        )
        suffix = " --yes" if config.asr.model in {"medium", "large-v3", "large-v3-turbo"} else ""
        console.print(
            f'  meeting-notes models download {config.asr.model} --config "{target}"{suffix}'
        )
    if config.summarization.enabled and config.summarization.backend == "lemonade":
        options = config.summarization.lemonade
        console.print(f"  Start Lemonade Server manually at: {options.base_url}")
        console.print(f'  meeting-notes configure --config "{target}" --provision --yes')


def run_models_status(output_json: bool = False, config_path: str | None = None) -> None:
    """Show model download status."""
    from meeting_notes.models import model_statuses

    config = load_config(config_path)
    statuses = model_statuses(cache_dir=project_cache_root(config))
    if output_json:
        typer.echo(json.dumps(statuses, indent=2))
        return
    table = Table(title="Managed GGML Models")
    table.add_column("Model")
    table.add_column("Installed")
    table.add_column("Verified")
    table.add_column("Path")
    for item in statuses:
        table.add_row(
            str(item["name"]),
            "yes" if item["installed"] else "no",
            "yes" if item["verified"] else "no",
            str(item["path"]),
        )
    console.print(table)


def run_models_info(model: str, backend: str = "whisper_cpp") -> None:
    """Show model information."""
    est = get_resource_estimate(model, backend)
    if est:
        console.print(f"Model: {est.model_name}")
        console.print(f"Backend: {est.backend}")
        console.print(f"Disk: {est.disk_size_mib} MiB")
        console.print(f"Runtime memory: {est.reference_memory_mb} MB")
        console.print(f"Recommended free RAM: {est.recommended_free_ram_gb:.1f} GB")
        console.print(f"Confidence: {est.confidence}")
        console.print(f"Source: {est.source}")
    else:
        console.print(
            f"[yellow]No resource data for model '{model}' with backend '{backend}'[/yellow]"
        )


def run_models_download(
    model: str,
    backend: str = "auto",
    yes: bool = False,
    config_path: str | None = None,
) -> None:
    """Download a model."""
    try:
        selected_config = load_config(config_path)
    except (ConfigNotFoundError, ConfigValidationError) as error:
        console.print(
            "[red]Managed model downloads require an active configuration so "
            "project.cache_dir is unambiguous.[/red]"
        )
        raise typer.Exit(2) from error
    if backend == "auto":
        backend = selected_config.runtime.asr_backend
    if backend == "lemonade":
        if model != "large-v3-turbo":
            console.print(
                "[red]The Lemonade adapter currently supports the canonical "
                "model name 'large-v3-turbo'.[/red]"
            )
            raise typer.Exit(2)
        selected_config.asr.model = model
        try:
            install_lemonade_asr(selected_config, yes=yes, interactive=False)
            target = _target_config_path(config_path)
            save_config(selected_config, target)
            console.print(
                f"[green]Verified Lemonade model installed: "
                f"{selected_config.asr.backend_options.lemonade.model_id}[/green]"
            )
        except RuntimeError as exc:
            console.print(f"[red]Lemonade model installation failed: {exc}[/red]")
            raise typer.Exit(1) from exc
        return
    if backend != "whisper_cpp":
        console.print("[red]--backend must be auto, whisper_cpp, or lemonade.[/red]")
        raise typer.Exit(2)
    from meeting_notes.artifacts import MODEL_ARTIFACTS
    from meeting_notes.models import ModelInstallError, download_model

    metadata = MODEL_ARTIFACTS.get(model)
    if metadata is None:
        console.print(f"[red]Unknown model '{model}'.[/red]")
        raise typer.Exit(2)
    if int(metadata["size"]) >= 1024**3 and not yes:
        console.print(
            f"[yellow]{model} is {int(metadata['size']) / 1024**3:.1f} GiB. "
            "Rerun with --yes to confirm.[/yellow]"
        )
        raise typer.Exit(1)
    try:
        path = download_model(model, cache_dir=project_cache_root(selected_config))
        if config_path is not None:
            target = _target_config_path(config_path)
            selected_config.asr.model = model
            selected_config.asr.model_path = str(path)
            selected_config.asr.model_cache_dir = str(path.parent)
            save_config(selected_config, target)
        console.print(f"[green]Verified model installed: {path}[/green]")
    except (ModelInstallError, OSError) as exc:
        console.print(f"[red]Model installation failed: {exc}[/red]")
        raise typer.Exit(1) from exc


def run_models_verify(
    model: str, backend: str = "whisper_cpp", config_path: str | None = None
) -> None:
    """Verify a downloaded model."""
    if backend != "whisper_cpp":
        console.print("[red]Managed verification supports only whisper_cpp.[/red]")
        raise typer.Exit(2)
    from meeting_notes.models import model_path, verify_model

    config = load_config(config_path)
    path = model_path(model, cache_dir=project_cache_root(config))
    if config.asr.model == model and config.asr.model_path:
        path = Path(config.asr.model_path)
    valid, detail = verify_model(model, path)
    if not valid:
        console.print(f"[red]{model}: {detail}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]{model}: verified ({path.resolve()})[/green]")


def run_runtime_status(output_json: bool = False, config_path: str | None = None) -> None:
    """Show managed runtime status."""
    from meeting_notes.runtime import installed_runtimes

    config = load_config(config_path)
    runtimes = installed_runtimes(cache_dir=project_cache_root(config))
    if output_json:
        typer.echo(json.dumps(runtimes, indent=2))
        return
    if not runtimes:
        console.print("[yellow]No managed whisper.cpp runtimes installed.[/yellow]")
        return
    table = Table(title="Managed whisper.cpp Runtimes")
    for heading in ("Version", "Backend", "Platform", "Architecture", "Healthy", "Executable"):
        table.add_column(heading)
    for item in runtimes:
        table.add_row(
            str(item.get("version", "")),
            str(item.get("backend", "")),
            str(item.get("platform", "")),
            str(item.get("architecture", "")),
            "yes" if item.get("healthy") else "no",
            str(item.get("executable_path", "")),
        )
    console.print(table)


def run_runtime_install(
    device: str = "cpu",
    version: str = WHISPER_CPP_VERSION,
    config_path: str | None = None,
    yes: bool = False,
) -> None:
    """Install a managed runtime and update config after success."""
    del yes  # Reserved for symmetry and future source-build confirmations.
    if device not in {"cpu", "vulkan", "cuda"}:
        console.print("[red]--device must be cpu, vulkan, or cuda.[/red]")
        raise typer.Exit(2)
    from meeting_notes.runtime import RuntimeInstallError

    try:
        config = load_config(config_path)
        config.runtime.device = device
        executable = install_whisper_runtime(config, version)
        if config_path is not None:
            target = _target_config_path(config_path)
            config.runtime.asr_backend = "whisper_cpp"
            save_config(config, target)
        console.print(f"[green]Verified {device} runtime installed: {executable.resolve()}[/green]")
    except (ConfigNotFoundError, ConfigValidationError) as error:
        console.print(
            "[red]Runtime installation requires an active configuration so "
            "project.cache_dir is unambiguous. Run 'meeting-notes configure' first.[/red]"
        )
        raise typer.Exit(1) from error
    except (RuntimeInstallError, OSError) as exc:
        console.print(f"[red]Runtime installation failed: {exc}[/red]")
        raise typer.Exit(1) from exc


def run_cache_status(*, config_path: str | None = None, output_json: bool = False) -> None:
    """Show first-party project and legacy cache usage."""
    from meeting_notes.storage import cache_inventory

    config = load_config(config_path)
    inventory = cache_inventory(config)
    if output_json:
        typer.echo(json.dumps(inventory, indent=2))
        return
    console.print("\n[bold]meeting-notes cache status[/bold]\n")
    for label in ("project", "legacy"):
        section = inventory[label]
        if not isinstance(section, dict):
            continue
        console.print(f"  {label.title()}: {section.get('root')}")
        console.print(f"    Total: {int(section.get('total_bytes', 0)) / (1024**3):.2f} GiB")
        values = section.get("sections")
        if isinstance(values, dict):
            for name in ("models", "runtimes", "diarization"):
                value = values.get(name)
                if isinstance(value, dict):
                    console.print(
                        f"    {name}: {int(value.get('bytes', 0)) / (1024**2):.1f} MiB"
                    )


def run_cache_migrate(*, config_path: str | None = None, yes: bool = False) -> None:
    """Migrate recognized per-user Whisper assets without changing ASR selection."""
    from meeting_notes.storage import cache_inventory, migrate_legacy_cache, project_cache_root

    config = load_config(config_path)
    target = _target_config_path(config_path)
    before = cache_inventory(config)
    legacy = before.get("legacy")
    legacy_bytes = int(legacy.get("total_bytes", 0)) if isinstance(legacy, dict) else 0
    console.print("\n[bold]Project-local cache migration[/bold]")
    console.print(f"  Destination: {project_cache_root(config)}")
    console.print(f"  Legacy storage detected: {legacy_bytes / (1024**3):.2f} GiB")
    console.print(f"  Active ASR remains: {config.runtime.asr_backend}/{config.runtime.device}")
    if not yes and not typer.confirm(
        "Copy, validate, and remove recognized legacy Whisper assets?", default=True
    ):
        raise typer.Exit(1)
    result = migrate_legacy_cache(config, target)
    console.print("[green]Project-local cache migration completed.[/green]")
    console.print(f"  Project cache: {result['project_cache']}")
    console.print(
        f"  Removed legacy data: {int(result['removed_legacy_bytes']) / (1024**3):.2f} GiB"
    )
    unknown = result.get("unknown_legacy_models")
    if isinstance(unknown, list) and unknown:
        console.print("[yellow]Unrecognized legacy model files were retained:[/yellow]")
        for path in unknown:
            console.print(f"  {path}")
    unknown_runtime = result.get("unknown_legacy_runtime_files")
    if isinstance(unknown_runtime, list) and unknown_runtime:
        console.print("[yellow]Unrecognized legacy runtime files were retained:[/yellow]")
        for path in unknown_runtime:
            console.print(f"  {path}")
