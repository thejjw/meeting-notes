"""Tests for configuration discovery, persistence, and validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import yaml
from typer.testing import CliRunner

from meeting_notes.cli import app
from meeting_notes.config import (
    DiarizationConfig,
    MeetingNotesConfig,
    SetupConfig,
    load_config,
    save_config,
)
from meeting_notes.configure import (
    _build_model_options,
    _create_safe_defaults,
    _default_model_index,
    _prompt_summarization_config,
)
from meeting_notes.errors import ConfigNotFoundError, ConfigValidationError
from meeting_notes.resources import MemoryDetection, SystemDiagnostics

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def offline_wizard() -> Iterator[None]:
    """Keep wizard choices independent of local Lemonade servers."""
    with (
        patch("meeting_notes.asr.lemonade.LemonadeASRBackend.is_available", return_value=False),
        patch(
            "meeting_notes.summarization.adapters.LemonadeAdapter.is_available", return_value=False
        ),
    ):
        yield


def test_defaults_require_explicit_overwrite(tmp_path: Path) -> None:
    """Download consent must not allow changing an existing configuration."""
    path = tmp_path / "settings.yaml"
    original = b"setup: {completed: true, profile: custom}\r\n"
    path.write_bytes(original)
    args = ["configure", "--config", str(path), "--accept-defaults", "--yes"]
    runner = CliRunner()
    with patch("meeting_notes.configure._provision_config") as provision:
        result = runner.invoke(app, [*args, "--provision"])
        assert result.exit_code == 1
        assert "--overwrite" in result.stderr
        assert path.read_bytes() == original
        provision.assert_not_called()

    with patch("meeting_notes.configure.detect_system", return_value=SystemDiagnostics()):
        result = runner.invoke(app, [*args, "--overwrite"])
    assert result.exit_code == 0
    assert "Install the Codex CLI" in result.stderr
    assert load_config(str(path)).setup.profile == "safe-cpu"
    (backup,) = tmp_path.glob("settings.yaml.*.bak")
    assert backup.read_bytes() == original


def test_concurrent_setup_preserves_first_config(tmp_path: Path) -> None:
    """Do not replace a config created while downloads were running."""
    path = tmp_path / "settings.yaml"
    path.write_bytes(b"other settings")
    with pytest.raises(FileExistsError):
        save_config(MeetingNotesConfig(), path, replace=False)
    assert path.read_bytes() == b"other settings"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("logged_in", [True, False])
def test_defaults_check_login_without_exposing_output(tmp_path: Path, logged_in: bool) -> None:
    """A failed login check warns without preventing offline setup."""
    diag = SystemDiagnostics()
    diag.tools.codex_available = True
    with (
        patch("meeting_notes.configure.detect_system", return_value=diag),
        patch("meeting_notes.configure._run_command", return_value=(logged_in, "private info")),
    ):
        result = CliRunner().invoke(
            app, ["configure", "--accept-defaults", "--config", str(tmp_path / "test.yaml")]
        )
    assert result.exit_code == 0
    assert ("codex login" in result.stderr) is not logged_in
    assert "private info" not in result.output


class TestConfigModels:
    """Test Pydantic config model construction and defaults."""

    def test_default_config_is_valid(self) -> None:
        config = MeetingNotesConfig()
        assert config.version == 1
        assert config.setup.completed is False
        assert config.runtime.device == "cpu"
        assert config.asr.model == "large-v3-turbo"
        assert config.asr.language == "ko"
        assert config.diarization.min_speakers == 2
        assert config.diarization.max_speakers is None
        assert config.diarization.device == "cpu"
        assert config.diarization.rocm_gpu_runtime_path is None

    def test_diarization_speaker_counts_are_validated(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            DiarizationConfig(num_speakers=0)
        with pytest.raises(ValueError, match="min_speakers must be less"):
            DiarizationConfig(min_speakers=5, max_speakers=4)

    def test_diarization_device_must_be_explicit(self) -> None:
        with pytest.raises(ValueError, match=r"auto.*no longer supported"):
            DiarizationConfig(device="auto")  # type: ignore[arg-type]

    def test_rocm_runtime_path_requires_hybrid_device(self) -> None:
        with pytest.raises(ValueError, match="only valid"):
            DiarizationConfig(device="cpu", rocm_gpu_runtime_path="runtime")
        config = DiarizationConfig(device="rocm-hybrid", rocm_gpu_runtime_path="runtime")
        assert config.rocm_gpu_runtime_path == "runtime"

    def test_config_from_dict(self) -> None:
        data = {
            "version": 1,
            "setup": {"completed": True, "profile": "safe-cpu"},
            "runtime": {"device": "vulkan"},
            "asr": {"model": "large-v3"},
        }
        config = MeetingNotesConfig(**data)
        assert config.setup.completed is True
        assert config.runtime.device == "vulkan"
        assert config.asr.model == "large-v3"

    def test_config_ignores_unknown_fields(self) -> None:
        # Pydantic v2 ignores extra fields by default
        config = MeetingNotesConfig(unknown_field="value")  # type: ignore[arg-type]
        assert config.version == 1

    def test_setup_completed_must_be_true(self) -> None:
        config = MeetingNotesConfig(setup=SetupConfig(completed=True))
        assert config.setup.completed is True

    def test_config_serialization_roundtrip(self) -> None:
        config = MeetingNotesConfig(
            setup=SetupConfig(completed=True, profile="safe-cpu"),
            runtime={"device": "cpu"},
        )
        data = config.model_dump()
        restored = MeetingNotesConfig(**data)
        assert restored.setup.profile == "safe-cpu"
        assert restored.runtime.device == "cpu"


class TestConfigSaveAndLoad:
    """Test atomic config write and discovery."""

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config = MeetingNotesConfig(
            setup=SetupConfig(completed=True, profile="test"),
        )
        save_config(config, config_path)
        assert config_path.exists()

        loaded = load_config(str(config_path))
        assert loaded.setup.profile == "test"

    def test_atomic_write_cleans_temp(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config = MeetingNotesConfig(setup=SetupConfig(completed=True))
        save_config(config, config_path)

        # No temp files should remain
        temp_files = list(tmp_path.glob("*.tmp"))
        assert len(temp_files) == 0

    def test_atomic_write_failure_preserves_error_and_cleans_temp(
        self,
        tmp_path: Path,
    ) -> None:
        config_path = tmp_path / "config.yaml"
        config = MeetingNotesConfig(setup=SetupConfig(completed=True))

        with (
            patch("meeting_notes.config.os.replace", side_effect=OSError("replace failed")),
            pytest.raises(OSError, match="replace failed"),
        ):
            save_config(config, config_path)

        assert list(tmp_path.glob("*.tmp")) == []
        assert not config_path.exists()

    def test_load_config_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigNotFoundError):
            load_config(str(tmp_path / "nonexistent.yaml"))

    def test_load_config_invalid_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text("not: [valid: yaml: {{", encoding="utf-8")
        with pytest.raises(ConfigValidationError):
            load_config(str(config_path))

    def test_load_config_incomplete_setup(self, tmp_path: Path) -> None:
        config_path = tmp_path / "incomplete.yaml"
        config = MeetingNotesConfig(setup=SetupConfig(completed=False))
        save_config(config, config_path)
        with pytest.raises(ConfigNotFoundError, match="not been completed"):
            load_config(str(config_path))


class TestConfigDiscovery:
    """Test config discovery order."""

    def test_explicit_path_takes_priority(self, tmp_path: Path) -> None:
        from meeting_notes.config import _resolve_config_path

        config_path = tmp_path / "explicit.yaml"
        config = MeetingNotesConfig(setup=SetupConfig(completed=True))
        save_config(config, config_path)

        result = _resolve_config_path(str(config_path))
        assert result == config_path

    def test_env_var_fallback(self, tmp_path: Path) -> None:
        from meeting_notes.config import _resolve_config_path

        config_path = tmp_path / "env-config.yaml"
        config = MeetingNotesConfig(setup=SetupConfig(completed=True))
        save_config(config, config_path)

        with patch.dict(os.environ, {"MEETING_NOTES_CONFIG": str(config_path)}):
            result = _resolve_config_path(None)
            assert result == config_path

    def test_explicit_nonexistent_path_returns_none(self) -> None:
        from meeting_notes.config import _resolve_config_path

        result = _resolve_config_path("/nonexistent/path/config.yaml")
        assert result is None


class TestProfiles:
    """Test profile-based config overrides."""

    def test_safe_cpu_profile(self, tmp_path: Path) -> None:
        profile_path = Path(__file__).parent.parent.parent / "config" / "profiles" / "safe-cpu.yaml"
        if profile_path.exists():
            data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
            assert data["runtime"]["device"] == "cpu"
            assert data["asr"]["model"] == "large-v3-turbo"

    def test_vulkan_profile(self, tmp_path: Path) -> None:
        profile_path = Path(__file__).parent.parent.parent / "config" / "profiles" / "vulkan.yaml"
        if profile_path.exists():
            data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
            assert data["runtime"]["device"] == "vulkan"
            assert data["asr"]["model"] == "large-v3"

    def test_nvidia_cuda_profile(self, tmp_path: Path) -> None:
        profiles_dir = Path(__file__).parent.parent.parent / "config" / "profiles"
        profile_path = profiles_dir / "nvidia-cuda.yaml"
        if profile_path.exists():
            data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
            assert data["runtime"]["device"] == "cuda"
            assert data["asr"]["model"] == "large-v3"
            assert data["asr"]["backend_options"]["whisper_cpp"]["flash_attention"] is False

    def test_wizard_cuda_selection_disables_flash_attention(self, tmp_path: Path) -> None:
        from meeting_notes.configure import _run_interactive_wizard
        from meeting_notes.resources import GPUDetection, SystemDiagnostics

        config_path = tmp_path / "config.yaml"
        diag = SystemDiagnostics()
        diag.gpu = GPUDetection(
            available=True,
            backend="cuda",
            device_name="RTX 5060 Ti",
            vram_gb=16.0,
            cuda_available=True,
        )

        with (
            patch("meeting_notes.configure.detect_system", return_value=diag),
            patch(
                "typer.prompt",
                side_effect=[
                    4,  # Backend: NVIDIA CUDA
                    1,  # Model: large-v3-turbo
                    "ko",  # Language
                    2,  # Summarization: disabled
                    "1",  # Naming: managed_copy
                ],
            ),
            patch(
                "typer.confirm",
                side_effect=[
                    False,  # Diarization: disabled
                    True,  # Save this configuration: yes
                    False,  # Provision runtime: no
                    False,  # Download model: no
                ],
            ),
        ):
            _run_interactive_wizard(str(config_path))

        saved = load_config(str(config_path))
        assert saved.runtime.device == "cuda"
        assert saved.asr.backend_options.whisper_cpp.flash_attention is False


class TestTranscriptionWizard:
    def test_recommends_turbo_when_memory_is_available(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.memory = MemoryDetection(
            total_ram_gb=16.0,
            available_ram_gb=8.0,
        )
        options = _build_model_options(diagnostics)

        assert options[0]["name"] == "large-v3-turbo"
        assert _default_model_index(options) == 1

    def test_recommends_small_when_turbo_cannot_fit(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.memory = MemoryDetection(
            total_ram_gb=2.0,
            available_ram_gb=1.5,
        )
        options = _build_model_options(diagnostics)

        selected = options[_default_model_index(options) - 1]
        assert selected["name"] == "small"

    def test_safe_defaults_fall_back_to_small_below_turbo_headroom(self, tmp_path: Path) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.memory = MemoryDetection(
            total_ram_gb=4.0,
            available_ram_gb=3.5,
        )
        config_path = tmp_path / "config.yaml"

        with patch("meeting_notes.configure.detect_system", return_value=diagnostics):
            _create_safe_defaults(str(config_path))

        assert load_config(str(config_path)).asr.model == "small"


class TestSummarizationWizard:
    def test_recommends_luna_for_codex(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.codex_available = True
        with patch("typer.prompt", side_effect=[1, 1, 1]):
            assert _prompt_summarization_config(diagnostics) == (
                "codex",
                "gpt-6-luna",
                None,
            )

    def test_selects_sol_and_astra_for_codex(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.codex_available = True
        with patch("typer.prompt", side_effect=[1, 2, 1]):
            assert _prompt_summarization_config(diagnostics) == (
                "codex",
                "gpt-6.2-sol",
                None,
            )
        with patch("typer.prompt", side_effect=[1, 3, 1]):
            assert _prompt_summarization_config(diagnostics) == (
                "codex",
                "gpt-6.3-astra",
                None,
            )

    def test_recommends_sonnet_for_claude(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.claude_available = True
        with patch("typer.prompt", side_effect=[1, 1, 1]):
            assert _prompt_summarization_config(diagnostics) == (
                "claude",
                "sonnet",
                None,
            )

    def test_claude_effort_can_be_selected(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.claude_available = True
        with patch("typer.prompt", side_effect=[1, 1, 4]):
            assert _prompt_summarization_config(diagnostics) == (
                "claude",
                "sonnet",
                "high",
            )

    def test_provider_default_is_null(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.codex_available = True
        with patch("typer.prompt", side_effect=[1, 4, 1]):
            assert _prompt_summarization_config(diagnostics) == ("codex", None, None)

    def test_codex_reasoning_effort_can_be_selected(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.codex_available = True
        with patch("typer.prompt", side_effect=[1, 1, 3]):
            assert _prompt_summarization_config(diagnostics) == (
                "codex",
                "gpt-6-luna",
                "medium",
            )

    def test_codex_custom_reasoning_effort_is_preserved(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.codex_available = True
        with patch("typer.prompt", side_effect=[1, 1, 5, "xhigh"]):
            assert _prompt_summarization_config(diagnostics) == (
                "codex",
                "gpt-6-luna",
                "xhigh",
            )

    def test_disabled_remains_default_choice(self) -> None:
        diagnostics = SystemDiagnostics()
        diagnostics.tools.codex_available = True
        diagnostics.tools.claude_available = True
        with patch("typer.prompt", return_value=4):
            assert _prompt_summarization_config(diagnostics) == ("none", None, None)
