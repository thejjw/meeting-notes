"""Profile selection, overlay, and validation tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from meeting_notes.config import MeetingNotesConfig
from meeting_notes.errors import ConfigurationError
from meeting_notes.profiles import apply_profile

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("name", "device", "model"),
    [
        ("safe-cpu", "cpu", "large-v3-turbo"),
        ("balanced", "cpu", "large-v3-turbo"),
        ("accuracy", "cpu", "large-v3"),
        ("nvidia-cuda", "cuda", "large-v3"),
        ("vulkan", "vulkan", "large-v3"),
        ("amd-rocm", "rocm", "large-v3"),
        ("amd-lemonade", "npu", "large-v3-turbo"),
    ],
)
def test_named_profile(
    name: str, device: str, model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resolve bundled profiles independently of the caller's working directory."""
    monkeypatch.chdir(tmp_path)
    config = MeetingNotesConfig()
    config.runtime.whisper_cpp_path = "cpu/whisper-cli"
    config.asr.model = "small"
    config.asr.model_path = "small.bin"
    config.asr.language = "en"
    result = apply_profile(config, name)
    assert result.runtime.device == device
    assert result.asr.model == model
    assert result.asr.model_path is None
    assert result.asr.language == "en"
    expected_binary = "cpu/whisper-cli" if device == "cpu" else "whisper-cli"
    assert result.runtime.whisper_cpp_path == expected_binary
    assert config.asr.model_path == "small.bin"
    assert config.runtime.whisper_cpp_path == "cpu/whisper-cli"


def test_custom_overlay(tmp_path: Path) -> None:
    """Merge dictionaries, replace sequences, and keep compatible artifact paths."""
    config = MeetingNotesConfig()
    config.asr.model_path = "turbo.bin"
    config.runtime.environment_overrides = {"BASE": "kept", "OTHER": "old"}
    config.asr.backend_options.whisper_cpp.extra_args = ["--old"]
    path = tmp_path / "custom.yml"
    path.write_text(
        "runtime:\n  environment_overrides: {OTHER: new}\n"
        "asr:\n  backend_options:\n    whisper_cpp:\n      extra_args: [--new]\n",
        encoding="utf-8",
    )
    result = apply_profile(config, str(path))
    assert result.runtime.environment_overrides == {"BASE": "kept", "OTHER": "new"}
    assert result.asr.backend_options.whisper_cpp.extra_args == ["--new"]
    assert result.asr.model_path == "turbo.bin"
    assert config.asr.backend_options.whisper_cpp.extra_args == ["--old"]


def test_explicit_replacements(tmp_path: Path) -> None:
    """Explicit binary and model paths supersede incompatible configured artifacts."""
    path = tmp_path / "gpu.yaml"
    path.write_text(
        "runtime: {device: cuda, whisper_cpp_path: cuda/whisper-cli}\n"
        "asr: {model: small, model_path: small.bin}\n",
        encoding="utf-8",
    )
    result = apply_profile(MeetingNotesConfig(), str(path))
    assert result.runtime.whisper_cpp_path == "cuda/whisper-cli"
    assert result.asr.model_path == "small.bin"


def test_quantization_change(tmp_path: Path) -> None:
    """Do not reuse an fp16 model for a quantized profile."""
    config = MeetingNotesConfig()
    config.asr.model_path = "fp16.bin"
    path = tmp_path / "quantized.yaml"
    path.write_text(
        "asr: {backend_options: {whisper_cpp: {model_variant: q5_0}}}", encoding="utf-8"
    )
    assert apply_profile(config, str(path)).asr.model_path is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[", "profile"),
        ("- item", "mapping"),
        ("", "mapping"),
        (
            "asr: {backend_options: {whisper_cpp: {typo: 1}}}",
            "asr.backend_options.whisper_cpp.typo",
        ),
        ("runtime: {threads: many}", "runtime.threads"),
        ("runtime: {device: bogus}", "runtime.device"),
        ("runtime: {asr_backend: bogus}", "runtime.asr_backend"),
        ("diarization: {min_speakers: 4, max_speakers: 2}", "min_speakers"),
    ],
)
def test_invalid_profile(tmp_path: Path, text: str, message: str) -> None:
    """Report YAML, key, type, and cross-field errors as configuration errors."""
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigurationError, match=message):
        apply_profile(MeetingNotesConfig(), str(path))


@pytest.mark.parametrize("profile", ["unknown-profile", "missing.yaml"])
def test_missing_profile(profile: str) -> None:
    """Identify the missing profile instead of silently running with defaults."""
    with pytest.raises(ConfigurationError, match=profile):
        apply_profile(MeetingNotesConfig(), profile)
