"""Tests for CLI commands."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from typer.testing import CliRunner

from meeting_notes.cli import app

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
        assert "finish setup" in " ".join(result.output.split())

    def test_config_status_no_config(self) -> None:
        result = runner.invoke(app, ["config", "status"])
        # Should not crash, even without config
        assert result.exit_code == 0 or "No configuration" in result.output


class TestCLIDoctor:
    """Test doctor command."""

    def test_doctor_runs(self) -> None:
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 0
        assert "Detected system" in result.output

    def test_doctor_json(self) -> None:
        result = runner.invoke(app, ["doctor", "--json"])
        assert result.exit_code == 0


class TestCLIModels:
    """Test models subcommands."""

    def test_models_list(self) -> None:
        result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 0
        assert "tiny" in result.output
        assert "large-v3" in result.output


class TestCLIProcess:
    """Test process command."""

    def test_process_no_config_fails(self) -> None:
        # Without config, process should fail with config error
        result = runner.invoke(app, ["process", "test.m4a", "--dry-run"])
        assert result.exit_code == 1
