"""Tests for CLI commands."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from meeting_notes.cli import app
from meeting_notes.resources import SystemDiagnostics

runner = CliRunner()


class TestCLIBasic:
    """Test basic CLI commands."""

    def test_version(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        with (Path(__file__).parents[2] / "pyproject.toml").open("rb") as manifest:
            version = tomllib.load(manifest)["project"]["version"]
        assert result.stdout.strip() == f"meeting-notes {version}"

    def test_help(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "meeting-notes" in result.output

    def test_configure_help(self) -> None:
        result = runner.invoke(app, ["configure", "--help"])
        assert result.exit_code == 0

    def test_config_help(self) -> None:
        result = runner.invoke(app, ["config", "--help"])
        assert result.exit_code == 0

    def test_doctor_help(self) -> None:
        result = runner.invoke(app, ["doctor", "--help"])
        assert result.exit_code == 0

    def test_process_help(self) -> None:
        result = runner.invoke(app, ["process", "--help"])
        assert result.exit_code == 0
        assert "--num-speakers" in result.output
        assert "--min-speakers" in result.output
        assert "--max-speakers" in result.output

    def test_clean_help(self) -> None:
        result = runner.invoke(app, ["clean", "--help"])
        assert result.exit_code == 0
        assert "--final-only" in result.output
        assert "--dry-run" in result.output

    def test_models_help(self) -> None:
        result = runner.invoke(app, ["models", "--help"])
        assert result.exit_code == 0

    def test_resources_help(self) -> None:
        result = runner.invoke(app, ["resources", "--help"])
        assert result.exit_code == 0

    def test_summarizers_test_help(self) -> None:
        result = runner.invoke(app, ["summarizers", "test", "--help"])
        assert result.exit_code == 0

    def test_clarify_help(self) -> None:
        result = runner.invoke(app, ["clarify", "--help"])
        assert result.exit_code == 0
        assert "template" in result.output
        assert "apply" in result.output

    def test_glossary_help(self) -> None:
        result = runner.invoke(app, ["glossary", "--help"])
        assert result.exit_code == 0
        assert "promote" in result.output

    def test_feedback_command_removed(self) -> None:
        result = runner.invoke(app, ["feedback", "--help"])
        assert result.exit_code != 0


@pytest.fixture
def no_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # An explicit environment path prevents fallback to project and user settings.
    monkeypatch.setenv("MEETING_NOTES_CONFIG", str(tmp_path / "missing.yaml"))


class TestCLIConfigCommands:
    """Test config subcommands."""

    def test_config_show_json(self, tmp_path: Path) -> None:
        """Piped output includes defaults and preserves Unicode without terminal formatting."""
        path = tmp_path / "config.yaml"
        path.write_text("setup: {completed: true, profile: 회의}", encoding="utf-8")
        result = runner.invoke(app, ["config", "show", "--json", "--config", str(path)])
        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["setup"]["profile"] == "회의"
        assert "asr_backend" in data["runtime"]

    def test_incomplete_setup(self, tmp_path: Path) -> None:
        """Status explains incomplete setup; JSON export fails without polluting stdout."""
        path = tmp_path / "config.yaml"
        path.write_text("setup: {completed: false}", encoding="utf-8")
        status = runner.invoke(app, ["config", "status", "--config", str(path)])
        assert status.exit_code == 0
        assert "finish setup" in " ".join(status.output.split())
        result = runner.invoke(app, ["config", "show", "--json", "--config", str(path)])
        assert result.exit_code == 1
        assert not result.stdout
        assert "finish setup" in " ".join(result.stderr.split())

    @pytest.mark.usefixtures("no_config")
    def test_config_status_no_config(self) -> None:
        result = runner.invoke(app, ["config", "status"])
        assert result.exit_code == 0
        assert "No configuration found" in result.stderr


@pytest.mark.usefixtures("no_config")
class TestCLIDoctor:
    """Test doctor command."""

    def test_doctor_runs(self) -> None:
        with patch("meeting_notes.diagnostics.detect_system", return_value=SystemDiagnostics()):
            result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "Detected system" in result.output

    def test_doctor_json(self) -> None:
        diag = SystemDiagnostics(os_name="Linux")
        diag.cpu.model_name = "회의 CPU " * 20
        with patch("meeting_notes.diagnostics.detect_system", return_value=diag):
            result = runner.invoke(app, ["doctor", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["cpu"]["model"] == diag.cpu.model_name
        assert data["configuration"]["configured"] is False
        assert "No valid configuration" in data["configuration"]["config_error"]


@pytest.mark.parametrize(
    ("command", "probe", "inventory"),
    [
        ("models", "meeting_notes.models.model_statuses", [{"model": "tiny", "verified": True}]),
        ("runtime", "meeting_notes.runtime.installed_runtimes", [{"backend": "cpu"}]),
        ("cache", "meeting_notes.storage.cache_inventory", {"project": {"root": "회의"}}),
    ],
)
def test_inventory_json(
    tmp_path: Path, command: str, probe: str, inventory: object
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("setup: {completed: true}", encoding="utf-8")
    with patch(probe, return_value=inventory):
        result = runner.invoke(app, [command, "status", "--json", "--config", str(path)])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == inventory


@pytest.mark.usefixtures("no_config")
@pytest.mark.parametrize("command", ["models", "runtime", "cache"])
def test_inventory_json_missing_config(command: str) -> None:
    result = runner.invoke(app, [command, "status", "--json"])
    assert result.exit_code == 1
    assert not result.stdout
    assert "No valid configuration" in " ".join(result.stderr.split())


class TestCLIModels:
    """Test models subcommands."""

    def test_models_list(self) -> None:
        result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 0
        assert "tiny" in result.output
        assert "large-v3" in result.output


class TestCLIProcess:
    """Test process command."""

    @pytest.mark.usefixtures("no_config")
    def test_process_no_config_fails(self) -> None:
        # Without config, process should fail with config error
        result = runner.invoke(app, ["process", "test.m4a", "--dry-run"])
        assert result.exit_code == 1
