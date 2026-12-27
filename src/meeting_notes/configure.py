"""Interactive setup, safe defaults, and configuration editing."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console

from meeting_notes import __version__
from meeting_notes.config import (
    DEFAULT_CONFIG_PATH,
    MeetingNotesConfig,
    SetupConfig,
    load_config,
    save_config,
)
from meeting_notes.errors import ConfigNotFoundError, ConfigValidationError
from meeting_notes.management import (
    install_lemonade_asr,
    install_lemonade_summarizer,
    install_whisper_model,
    install_whisper_runtime,
    print_provisioning_commands,
    provision_config,
)
from meeting_notes.resources import (
    SystemDiagnostics,
    check_model_fit,
    codex_logged_in,
    detect_system,
    format_diagnostics_table,
    get_resource_estimate,
)

console = Console(stderr=True)


def _is_tty() -> bool:
    """Check if stdin/stdout are TTYs."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def run_configure(
    config_path: str | None = None,
    accept_defaults: bool = False,
    show_detected: bool = False,
    no_configure: bool = False,
    provision: bool = False,
    yes: bool = False,
    overwrite: bool = False,
) -> None:
    """Run the configuration wizard or create safe defaults."""
    if overwrite and not accept_defaults:
        raise typer.BadParameter("--overwrite requires --accept-defaults.")
    if no_configure:
        console.print(
            "[red]Configuration required. Run 'meeting-notes configure' "
            "or use '--accept-defaults'.[/red]"
        )
        raise typer.Exit(1)

    if show_detected:
        diag = detect_system()
        console.print(format_diagnostics_table(diag))
        from meeting_notes.diarization.acceleration import probe_rocm

        rocm = probe_rocm(MeetingNotesConfig())
        console.print(f"\nDiarization ROCm hybrid: {rocm.state}\n  {rocm.detail}")
        from meeting_notes.asr.lemonade import LemonadeASRBackend

        lemonade_ready = LemonadeASRBackend().is_available()
        vulkan_ready = bool(diag.gpu.vulkan_devices)
        if rocm.state in {"eligible", "ready"} and lemonade_ready and vulkan_ready:
            console.print(
                "\nQwen3-ASR Lemonade Vulkan + ROCm aligner: available as an explicit GPU opt-in\n"
                "  Run `meeting-notes asr setup --backend qwen3_asr_lemonade`."
            )
        elif rocm.state in {"eligible", "ready"} and not lemonade_ready:
            console.print(
                "\nQwen3-ASR Lemonade Vulkan + ROCm aligner: AMD GPU is eligible; start Lemonade "
                "Server to enable setup."
            )
        elif rocm.state in {"eligible", "ready"}:
            console.print(
                "\nQwen3-ASR Lemonade Vulkan + ROCm aligner: the ROCm Python path is "
                "eligible, but no Vulkan GPU was detected. Update the AMD graphics driver "
                "before enabling this backend."
            )
        return

    if accept_defaults:
        _create_safe_defaults(config_path, provision=provision, yes=yes, overwrite=overwrite)
        return

    if not _is_tty():
        console.print(
            "[yellow]Non-interactive environment detected.[/yellow]\n"
            "Run: meeting-notes configure --accept-defaults\n"
            f"Or create config at: {config_path or DEFAULT_CONFIG_PATH}"
        )
        raise typer.Exit(1)

    _run_interactive_wizard(config_path)


def _check_codex_login(diag: SystemDiagnostics) -> None:
    """Warn before setup without sending a prompt or displaying credential details."""
    if not diag.tools.codex_available:
        console.print("Install the Codex CLI and run `codex login` before summarizing.")
    elif not codex_logged_in():
        console.print("Could not confirm Codex login. Run `codex login` before summarizing.")


def _save_setup(config: MeetingNotesConfig, target: Path, *, overwrite: bool) -> None:
    """Protect configs created by another process during provisioning."""
    try:
        save_config(config, target, replace=overwrite)
    except FileExistsError as exc:
        typer.echo(f"Configuration already exists: {target}. No settings changed.", err=True)
        raise typer.Exit(1) from exc


def _create_safe_defaults(
    config_path: str | None = None,
    *,
    provision: bool = False,
    yes: bool = False,
    overwrite: bool = False,
) -> None:
    """Create a safe CPU-only configuration without interaction."""
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if target.exists() and not overwrite:
        typer.echo(
            f"Configuration already exists: {target}. "
            "Use --overwrite to back it up and replace it with defaults.",
            err=True,
        )
        raise typer.Exit(1)

    diag = detect_system()
    _check_codex_login(diag)
    config = MeetingNotesConfig(
        setup=SetupConfig(
            completed=True,
            profile="safe-cpu",
            created_by_version=__version__,
        ),
    )

    # Adjust model based on available memory
    if diag.memory.available_ram_gb < 4.1:
        config.asr.model = "small"

    if provision:
        provision_config(config, yes=yes)
    if overwrite and target.exists():
        backup = target.with_suffix(f".yaml.{target.stat().st_mtime_ns}.bak")
        shutil.copy2(target, backup)
        console.print(f"[dim]Backup saved: {backup}[/dim]")
    _save_setup(config, target, overwrite=overwrite)
    console.print(f"[green]Safe CPU configuration written to: {target}[/green]")
    if provision:
        console.print(
            "Runtime and model verified. You can now run: meeting-notes process <audio-file>"
        )
    else:
        print_provisioning_commands(config, target)


def _prompt_summarization_config(
    diag: SystemDiagnostics,
) -> tuple[str, str | None, str | None]:
    """Prompt for an installed summarizer and its requested model."""
    available: list[tuple[str, str]] = []
    if diag.tools.codex_available:
        available.append(("codex", "Codex CLI"))
    if diag.tools.claude_available:
        available.append(("claude", "Claude Code"))
    from meeting_notes.summarization.adapters import LemonadeAdapter

    lemonade_url = "http://127.0.0.1:13305"
    lemonade_ready = LemonadeAdapter(
        base_url=lemonade_url,
        connect_timeout_seconds=0.75,
    ).is_available()
    lemonade_state = "detected" if lemonade_ready else "start server manually"
    available.append(("lemonade", f"AMD Lemonade local Markdown ({lemonade_state})"))

    console.print(
        "[yellow]Summarization sends transcript text to the selected AI provider.[/yellow]"
    )
    for index, (_, label) in enumerate(available, 1):
        console.print(f"  [{index}] {label}")
    disabled_index = len(available) + 1
    console.print(f"  [{disabled_index}] Disabled (default)")
    choice = int(
        typer.prompt("Select summarization backend", default=str(disabled_index), type=int)
    )
    if choice == disabled_index:
        return "none", None, None
    if choice < 1 or choice > len(available):
        console.print("[red]Invalid summarization backend.[/red]")
        raise typer.Exit(1)

    backend = available[choice - 1][0]
    if backend == "lemonade":
        choices = [
            (
                "Gemma-4-26B-A4B-it-MTP-GGUF",
                "Gemma 4 26B A4B MTP (recommended local model)",
            ),
            ("custom", "Custom Lemonade model ID"),
        ]
    elif backend == "codex":
        choices = [
            ("gpt-6-luna", "GPT-6 Luna (recommended: fast, cost-effective summarization)"),
            ("gpt-6.2-sol", "GPT-6.2 Sol (balanced quality and cost)"),
            ("gpt-6.3-astra", "GPT-6.3 Astra (flagship quality and complex reasoning)"),
            (None, "Provider default"),
            ("custom", "Custom model ID"),
        ]
    else:
        choices = [
            ("sonnet", "Latest Sonnet (recommended: balanced cost and quality)"),
            ("opus", "Latest Opus (flagship quality)"),
            (None, "Provider default"),
            ("custom", "Custom model ID"),
        ]
    for index, (_, label) in enumerate(choices, 1):
        console.print(f"  [{index}] {label}")
    model_choice = int(typer.prompt("Select summarization model", default="1", type=int))
    if model_choice < 1 or model_choice > len(choices):
        console.print("[red]Invalid summarization model.[/red]")
        raise typer.Exit(1)
    model = choices[model_choice - 1][0]
    if model == "custom":
        model = typer.prompt("Model ID").strip()
        if not model:
            console.print("[red]Model ID cannot be blank.[/red]")
            raise typer.Exit(1)
    reasoning_effort: str | None = None
    if backend in {"codex", "claude"}:
        effort_choices = [
            (None, "Provider default (recommended)"),
            ("low", "Low (fastest and most economical)"),
            ("medium", "Medium (balanced)"),
            ("high", "High (more thorough)"),
            ("custom", "Custom reasoning effort"),
        ]
        provider_label = "Codex" if backend == "codex" else "Claude"
        console.print(f"\n{provider_label} reasoning effort")
        for index, (_, label) in enumerate(effort_choices, 1):
            console.print(f"  [{index}] {label}")
        effort_choice = int(typer.prompt("Select reasoning effort", default="1", type=int))
        if effort_choice < 1 or effort_choice > len(effort_choices):
            console.print("[red]Invalid reasoning effort.[/red]")
            raise typer.Exit(1)
        reasoning_effort = effort_choices[effort_choice - 1][0]
        if reasoning_effort == "custom":
            reasoning_effort = typer.prompt("Reasoning effort").strip()
            if not reasoning_effort:
                console.print("[red]Reasoning effort cannot be blank.[/red]")
                raise typer.Exit(1)
    return backend, model, reasoning_effort


def _run_interactive_wizard(config_path: str | None = None) -> None:
    """Run the interactive configuration wizard."""
    diag = detect_system()

    console.print("\n[bold]meeting-notes Configuration Wizard[/bold]\n")
    console.print(format_diagnostics_table(diag))
    console.print()

    # Step 1: Backend selection
    console.print("[bold]Execution options[/bold]\n")
    backend_options = _build_backend_options(diag)
    for i, opt in enumerate(backend_options, 1):
        compat = opt["compatibility"]
        compat_color = (
            "green" if compat == "available" else ("yellow" if "warning" in compat else "red")
        )
        console.print(f"  [{i}] {opt['name']}")
        console.print(f"      Backend: {opt['backend']}")
        console.print(f"      Model: {opt['model']}")
        console.print(f"      Estimated memory: {opt['memory']}")
        console.print(f"      Recommended RAM: {opt['recommended_ram']}")
        console.print(f"      Compatibility: [{compat_color}]{compat}[/{compat_color}]")
        if opt.get("notes"):
            console.print(f"      Notes: {opt['notes']}")
        console.print()

    default_backend_idx = 1
    choice = int(typer.prompt("Select an option", default=str(default_backend_idx), type=int))
    if choice < 1 or choice > len(backend_options):
        console.print("[red]Invalid choice.[/red]")
        raise typer.Exit(1)
    selected_backend = backend_options[choice - 1]

    lemonade_url: str | None = None
    if selected_backend["runtime_asr_backend"] == "lemonade":
        default_url = "http://127.0.0.1:13305"
        lemonade_url = (
            str(typer.prompt("Lemonade Server URL", default=default_url)).strip().rstrip("/")
        )
        from meeting_notes.asr.lemonade import LemonadeASRBackend

        lemonade = LemonadeASRBackend(
            base_url=lemonade_url,
            connect_timeout_seconds=1.5,
        )
        if lemonade.is_available():
            console.print(f"[green]Lemonade Server found at {lemonade_url}.[/green]")
        else:
            console.print(
                f"[yellow]Lemonade Server is not reachable at {lemonade_url}.[/yellow]\n"
                "Start Lemonade Server manually, then retry provisioning. "
                "You can verify it with: lemonade status"
            )

    # Step 2: Model selection
    console.print(f"\n[bold]Models compatible with {selected_backend['name']}[/bold]\n")
    if selected_backend["runtime_asr_backend"] == "lemonade":
        model_options = [
            {
                "name": "large-v3-turbo",
                "accuracy": "recommended multilingual Whisper model",
                "download": "~1.5 GiB, managed by Lemonade",
                "runtime_memory": "managed by Lemonade",
                "recommended_ram": "managed by Lemonade",
                "fit": "available through Lemonade catalogue",
            }
        ]
    else:
        model_options = _build_model_options(diag, selected_backend["runtime_device"])
    default_model_idx = _default_model_index(model_options)
    for i, opt in enumerate(model_options, 1):
        fit = opt["fit"]
        fit_color = "green" if fit == "available" else ("yellow" if "warning" in fit else "red")
        console.print(f"  [{i}] {opt['name']} {'(default)' if i == default_model_idx else ''}")
        console.print(f"      Accuracy: {opt['accuracy']}")
        console.print(f"      Download: {opt['download']}")
        console.print(f"      Runtime memory: {opt['runtime_memory']}")
        console.print(f"      Recommended RAM: {opt['recommended_ram']}")
        console.print(f"      Fit: [{fit_color}]{fit}[/{fit_color}]")
        console.print()

    choice = int(typer.prompt("Select a model", default=str(default_model_idx), type=int))
    if choice < 1 or choice > len(model_options):
        console.print("[red]Invalid choice.[/red]")
        raise typer.Exit(1)
    selected_model = model_options[choice - 1]

    # Step 3: Language
    console.print("\n[bold]Language settings[/bold]\n")
    console.print("  ko: Korean-dominant dialogue, including ordinary English terms")
    console.print("  en: English-dominant dialogue")
    console.print("  Other languages: enter an ISO code such as ja, zh, fr, de, or es")
    console.print(
        "  auto: detect one dominant language per ASR chunk; not sentence-level language switching"
    )
    lang = typer.prompt("Default language", default="ko (Korean)")
    lang_code = lang.split()[0] if lang else "ko"

    # Step 4: Diarization
    console.print("\n[bold]Speaker diarization[/bold]\n")
    enable_diarization = typer.confirm("Enable speaker diarization?", default=False)
    diarization_device = "cpu"
    if enable_diarization:
        from meeting_notes.diarization.acceleration import (
            ROCM_INSTALLED_MIB,
            probe_rocm,
        )

        rocm = probe_rocm(MeetingNotesConfig())
        if rocm.state in {"eligible", "ready"}:
            console.print(
                f"[green]Optional AMD ROCm hybrid acceleration is {rocm.state}.[/green]\n"
                f"  {rocm.detail}\n"
                f"  Project-local storage: approximately "
                f"{ROCM_INSTALLED_MIB / 1024:.1f} GiB"
            )
            if typer.confirm("Opt in to GPU-accelerated speaker embeddings?", default=False):
                diarization_device = "rocm-hybrid"
        elif rocm.state == "prerequisites-missing":
            console.print(f"[dim]ROCm acceleration not ready: {rocm.detail}[/dim]")

    # Step 5: Summarization
    console.print("\n[bold]Summarization[/bold]\n")
    summarization_backend, summarization_model, reasoning_effort = _prompt_summarization_config(
        diag
    )
    enable_summarization = summarization_backend != "none"

    # Step 6: Naming mode
    console.print("\n[bold]File naming[/bold]\n")
    console.print("  [1] managed_copy (default) — keep original, create finalized copy in job dir")
    console.print("  [2] in_place — rename original recording after success")
    console.print("  [3] none — no file renaming")
    naming_choice = typer.prompt("Select naming mode", default="1")
    naming_modes = {"1": "managed_copy", "2": "in_place", "3": "none"}
    naming_mode = naming_modes.get(naming_choice, "managed_copy")

    # Build config
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    asr_config: dict[str, object] = {
        "model": selected_model["name"],
        "language": lang_code,
    }
    if lemonade_url:
        asr_config["model_path"] = None
        asr_config["backend_options"] = {
            "lemonade": {
                "base_url": lemonade_url,
                "model_id": "Whisper-Large-v3-Turbo",
            }
        }
    elif selected_backend["runtime_device"] == "cuda":
        asr_config["backend_options"] = {
            "whisper_cpp": {
                "flash_attention": False,
            }
        }
    config = MeetingNotesConfig.model_validate(
        {
            "setup": {
                "completed": True,
                "profile": selected_backend["profile"],
                "created_by_version": __version__,
            },
            "runtime": {
                "device": selected_backend["runtime_device"],
                "asr_backend": selected_backend["runtime_asr_backend"],
            },
            "asr": asr_config,
            "diarization": {
                "enabled": enable_diarization,
                "device": diarization_device,
            },
            "summarization": {
                "enabled": enable_summarization,
                "backend": summarization_backend,
                "codex": {
                    "model": summarization_model if summarization_backend == "codex" else None,
                    "reasoning_effort": reasoning_effort,
                },
                "claude": {
                    "model": summarization_model if summarization_backend == "claude" else None,
                    "effort": reasoning_effort if summarization_backend == "claude" else None,
                },
                "lemonade": {
                    "base_url": lemonade_url or "http://127.0.0.1:13305",
                    "model_id": (
                        summarization_model
                        if summarization_backend == "lemonade"
                        else "Gemma-4-26B-A4B-it-MTP-GGUF"
                    ),
                },
            },
            "naming": {"recording_mode": naming_mode},
        }
    )

    # Preview and confirm
    console.print("\n[bold]Resolved configuration[/bold]\n")
    console.print(f"  Profile: {config.setup.profile}")
    console.print(f"  Backend: {config.runtime.asr_backend}")
    console.print(f"  Device: {config.runtime.device}")
    console.print(f"  Model: {config.asr.model}")
    console.print(f"  Language: {config.asr.language}")
    console.print(f"  Diarization: {'enabled' if config.diarization.enabled else 'disabled'}")
    if config.diarization.enabled:
        console.print(f"  Diarization device: {config.diarization.device}")
    console.print(f"  Summarization: {'enabled' if config.summarization.enabled else 'disabled'}")
    if config.summarization.enabled:
        if config.summarization.backend == "codex":
            model = config.summarization.codex.model
        elif config.summarization.backend == "claude":
            model = config.summarization.claude.model
        else:
            model = config.summarization.lemonade.model_id
        console.print(f"  Summarization backend: {config.summarization.backend}")
        console.print(f"  Summarization model: {model or 'provider default'}")
        if config.summarization.backend in {"codex", "claude"}:
            effort = (
                config.summarization.codex.reasoning_effort
                if config.summarization.backend == "codex"
                else config.summarization.claude.effort
            )
            console.print(f"  Reasoning effort: {effort or 'provider default'}")
    console.print(f"  Naming mode: {config.naming.recording_mode}")
    console.print(f"  Config path: {target}")
    console.print()

    if config.summarization.enabled and config.summarization.backend == "codex":
        _check_codex_login(diag)
    exists = target.exists()
    prompt = "Replace existing configuration?" if exists else "Save this configuration?"
    if not typer.confirm(prompt, default=not exists):
        console.print("[yellow]Configuration cancelled.[/yellow]")
        raise typer.Exit(0)

    if config.runtime.asr_backend == "lemonade":
        provision_runtime = False
        provision_model = typer.confirm(
            "Download/install and load the model through Lemonade now?",
            default=True,
        )
    else:
        provision_runtime = typer.confirm(
            "Provision the selected whisper.cpp runtime?", default=True
        )
        provision_model = typer.confirm("Download and verify the selected model?", default=True)
    provision_summarizer = False
    if config.summarization.backend == "lemonade":
        provision_summarizer = typer.confirm(
            "Download/install and load the Lemonade summarization model now?",
            default=True,
        )
    try:
        if provision_runtime:
            install_whisper_runtime(config)
        if provision_model:
            if config.runtime.asr_backend == "lemonade":
                install_lemonade_asr(config, yes=False, interactive=True)
            else:
                install_whisper_model(config, yes=False, interactive=True)
        if provision_summarizer:
            install_lemonade_summarizer(config, yes=False, interactive=True)
    except Exception as exc:
        console.print(f"[red]Provisioning failed: {exc}[/red]")
        console.print(
            "[yellow]The previous configuration and installs were left unchanged.[/yellow]"
        )
        raise typer.Exit(1) from exc

    _save_setup(config, target, overwrite=exists)
    console.print(f"[green]Configuration saved to: {target}[/green]")
    if provision_model and (provision_runtime or config.runtime.asr_backend == "lemonade"):
        console.print("\nRuntime and transcription model verified.")
    else:
        print_provisioning_commands(config, target)
    if config.diarization.enabled:
        acceleration = config.diarization.device
        console.print(
            "\nSpeaker diarization requires dependency setup followed by one guided step:\n"
            "  uv sync --extra diarization\n"
            f"  uv run meeting-notes diarization setup --acceleration {acceleration} "
            f'--config "{target}"\n'
            "A portable backup can be used instead of Hugging Face login:\n"
            f"  uv run meeting-notes diarization setup --acceleration {acceleration} "
            f'--model-archive "<backup.zip>" --config "{target}"\n'
            "Then verify with:\n"
            f'  uv run meeting-notes doctor --config "{target}"'
        )
    elif provision_runtime and provision_model:
        console.print("Run: meeting-notes process <audio-file>")


def _build_backend_options(diag: SystemDiagnostics) -> list[dict[str, str]]:
    """Build the list of backend options for the wizard."""
    options: list[dict[str, str]] = []

    # Safe CPU (always available)
    options.append(
        {
            "name": "Safe CPU (default)",
            "backend": "whisper.cpp CPU",
            "model": "large-v3-turbo",
            "memory": "~2.1 GB",
            "recommended_ram": ">= 4.1 GB",
            "compatibility": "available",
            "notes": "slowest but most portable and least driver-dependent",
            "profile": "safe-cpu",
            "runtime_device": "cpu",
            "runtime_asr_backend": "whisper_cpp",
        }
    )

    # AMD Lemonade (external server, opt-in)
    from meeting_notes.asr.lemonade import LemonadeASRBackend

    lemonade_url = "http://127.0.0.1:13305"
    lemonade = LemonadeASRBackend(
        base_url=lemonade_url,
        connect_timeout_seconds=0.75,
    )
    lemonade_ready = lemonade.is_available()
    lemonade_compatibility = "available" if lemonade_ready else "server not running"
    lemonade_notes = (
        f"detected at {lemonade_url}"
        if lemonade_ready
        else f"start Lemonade Server manually; default URL is {lemonade_url}"
    )
    vulkan_detected = bool(diag.gpu.vulkan_devices)
    options.append(
        {
            "name": "AMD Lemonade Vulkan (opt-in)",
            "backend": "Lemonade Server / whisper.cpp Vulkan",
            "model": "large-v3-turbo",
            "memory": "managed by Lemonade",
            "recommended_ram": "system dependent",
            "compatibility": (lemonade_compatibility if vulkan_detected else "Vulkan not detected"),
            "notes": lemonade_notes,
            "profile": "amd-lemonade-vulkan",
            "runtime_device": "vulkan",
            "runtime_asr_backend": "lemonade",
        }
    )
    options.append(
        {
            "name": "AMD Lemonade NPU (opt-in)",
            "backend": "Lemonade Server / whisper.cpp NPU",
            "model": "large-v3-turbo",
            "memory": "managed by Lemonade",
            "recommended_ram": "system dependent",
            "compatibility": lemonade_compatibility,
            "notes": lemonade_notes,
            "profile": "amd-lemonade-npu",
            "runtime_device": "npu",
            "runtime_asr_backend": "lemonade",
        }
    )

    # CUDA
    cuda_compat = "available" if diag.gpu.cuda_available else "not available"
    cuda_notes = "" if diag.gpu.cuda_available else "NVIDIA CUDA not detected"
    options.append(
        {
            "name": "NVIDIA CUDA",
            "backend": "whisper.cpp CUDA (managed cuBLAS)",
            "model": "large-v3",
            "memory": f"~{diag.gpu.vram_gb:.1f} GB VRAM detected"
            if diag.gpu.cuda_available
            else "~10 GB VRAM needed",
            "recommended_ram": ">= 12 GB",
            "compatibility": cuda_compat,
            "notes": cuda_notes,
            "profile": "nvidia-cuda",
            "runtime_device": "cuda",
            "runtime_asr_backend": "whisper_cpp",
        }
    )

    return options


def _build_model_options(diag: SystemDiagnostics, device: str = "cpu") -> list[dict[str, str]]:
    """Build model options filtered by compatibility."""
    models = [
        (
            "large-v3-turbo",
            "recommended: near large-v3 multilingual accuracy with faster transcription",
            "~1.5 GiB",
            "~2.1 GB",
            "~4.1 GB",
        ),
        (
            "small",
            "lighter, but less accurate for multilingual transcription",
            "466 MiB",
            "~852 MB",
            "~2.9 GB",
        ),
        (
            "medium",
            "translation-capable; slower and less accurate than turbo for transcription",
            "1.5 GiB",
            "~2.1 GB",
            "~4.1 GB",
        ),
        ("large-v3", "highest standard Whisper profile", "2.9 GiB", "~3.9 GB", "~5.9 GB"),
    ]

    options: list[dict[str, str]] = []
    for name, accuracy, download, runtime_mem, recommended in models:
        est = get_resource_estimate(name, "whisper_cpp")
        fit = "unknown"
        if est:
            fit_status, _ = check_model_fit(est, diag)
            fit = fit_status

        options.append(
            {
                "name": name,
                "accuracy": accuracy,
                "download": f"{download} [official reference]",
                "runtime_memory": f"{runtime_mem} [official reference]",
                "recommended_ram": f"{recommended} [estimated]",
                "fit": fit,
            }
        )

    return options


def _default_model_index(model_options: list[dict[str, str]]) -> int:
    """Choose turbo unless it cannot meet the detected minimum memory."""
    turbo = next(
        (
            index
            for index, option in enumerate(model_options, 1)
            if option["name"] == "large-v3-turbo"
        ),
        1,
    )
    small = next(
        (index for index, option in enumerate(model_options, 1) if option["name"] == "small"),
        turbo,
    )
    return small if model_options[turbo - 1]["fit"] in {"not_detected", "incompatible"} else turbo


def show_config(
    resolved: bool = False, config_path: str | None = None, *, output_json: bool = False
) -> None:
    """Show current configuration."""
    try:
        config = load_config(config_path)
    except (ConfigNotFoundError, ConfigValidationError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e

    if output_json:
        typer.echo(config.model_dump_json(indent=2))
        return

    if not resolved:
        from meeting_notes.config import resolve_config_path

        console.print(f"Config path: {resolve_config_path(config_path)}")
        console.print(f"Profile: {config.setup.profile}")
    console.print_json(config.model_dump_json(indent=2))


def config_edit_cmd(config_path: str | None = None) -> None:
    """Open configuration file in editor."""
    from meeting_notes.config import resolve_config_path

    path = resolve_config_path(config_path)
    if not path:
        console.print(
            "[yellow]No config file to edit. Run 'meeting-notes configure' first.[/yellow]"
        )
        raise typer.Exit(1)

    editor = os.environ.get("EDITOR", os.environ.get("VISUAL", "notepad"))
    if os.name == "nt":
        subprocess.run(f'{editor} "{path}"', shell=True, check=False)
    else:
        os.execlp(editor, editor, str(path))


def config_reset_cmd(config_path: str | None = None) -> None:
    """Reset configuration to safe defaults."""
    _create_safe_defaults(config_path, overwrite=True)
