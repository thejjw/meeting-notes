"""Load transient settings for a single meeting-notes invocation."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml
from pydantic import BaseModel

from meeting_notes.config import ASRBackendOptions, MeetingNotesConfig, RuntimeConfig
from meeting_notes.errors import ConfigurationError

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable


def _profile_path(profile: str) -> Traversable:
    path = Path(profile)
    if path.suffix.lower() in {".yaml", ".yml"}:
        return path.expanduser()

    if profile and path.name == profile:
        candidate = files("meeting_notes").joinpath("presets", f"{profile}.yaml")
        if candidate.is_file():
            return candidate
    raise ConfigurationError(
        f"Unknown profile {profile!r}. Choose a bundled profile "
        "(for example, safe-cpu) or supply a .yaml or .yml file path."
    )


def _overlay(
    data: dict[str, Any], overrides: dict[object, Any], model: object, prefix: str = ""
) -> None:
    # Reject typos in model fields, but allow arbitrary keys in user dictionaries.
    for key, value in overrides.items():
        if not isinstance(key, str):
            raise ValueError(f"Expected a string key at {prefix}{key!r}")
        child = None
        if isinstance(model, BaseModel):
            if key not in type(model).model_fields:
                raise ValueError(f"Unknown setting {prefix}{key}")
            child = getattr(model, key)
        current = data.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _overlay(
                cast("dict[str, Any]", current),
                cast("dict[object, Any]", value),
                child,
                f"{prefix}{key}.",
            )
        else:
            data[key] = value


def apply_profile(config: MeetingNotesConfig, profile: str) -> MeetingNotesConfig:
    """Apply a named or explicit YAML profile without changing the saved configuration."""
    try:
        path = _profile_path(profile)
        raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError("Expected a non-empty YAML mapping of configuration settings")
        overrides = cast("dict[object, Any]", raw)
        data = config.model_dump()
        _overlay(data, overrides, config)
        result = MeetingNotesConfig.model_validate(data, strict=True)
    except (OSError, ValueError, yaml.YAMLError, RuntimeError) as exc:
        raise ConfigurationError(f"Cannot load profile {profile!r}: {exc}") from exc

    runtime = result.runtime
    backend_changed = runtime.asr_backend != config.runtime.asr_backend
    device_changed = runtime.device != config.runtime.device
    if backend_changed or device_changed:
        backend = runtime.asr_backend
        if backend not in ASRBackendOptions.model_fields and backend != "whisper_cpp_docker":
            raise ConfigurationError(
                f"Unknown runtime.asr_backend {backend!r} in profile {profile!r}"
            )
        devices = {
            "whisper_cpp": {"cpu", "cuda", "vulkan", "rocm"},
            "lemonade": {"npu", "vulkan"},
            "qwen3_asr_lemonade": {"rocm"},
        }.get(backend, {"cpu", "cuda", "rocm", "auto"})
        if runtime.device not in devices:
            raise ConfigurationError(
                f"Invalid runtime.device {runtime.device!r} for {backend} in profile {profile!r}; "
                f"choose from {', '.join(sorted(devices))}."
            )
        if "whisper_cpp_path" not in overrides.get("runtime", {}):
            runtime.whisper_cpp_path = RuntimeConfig().whisper_cpp_path

    # A whisper.cpp model is portable across devices, but not quantizations.
    variant_changed = (
        runtime.asr_backend in {"whisper_cpp", "whisper_cpp_docker"}
        and result.asr.backend_options.whisper_cpp.model_variant
        != config.asr.backend_options.whisper_cpp.model_variant
    )
    if (
        backend_changed or result.asr.model != config.asr.model or variant_changed
    ) and "model_path" not in overrides.get("asr", {}):
        result.asr.model_path = None
    return result
