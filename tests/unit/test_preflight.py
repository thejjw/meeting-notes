"""Stage-sensitive preflight tests with no installed tools, models or credentials required."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest

from meeting_notes.config import MeetingNotesConfig
from meeting_notes.diarization.acceleration import RocmRuntimeError
from meeting_notes.errors import JobError
from meeting_notes.preflight import check_dependencies, check_disk_space

if TYPE_CHECKING:
    from pathlib import Path


def test_disabled_and_unplanned_dependencies_are_not_probed() -> None:
    config = MeetingNotesConfig()
    with (
        patch("meeting_notes.preflight.version", side_effect=PackageNotFoundError("pyannote")),
        patch("subprocess.run", side_effect=AssertionError("unexpected provider probe")),
    ):
        check_dependencies(config, ["prepare", "render"], local_only=True)
        config.summarization.enabled = config.diarization.enabled = False
        check_dependencies(config, ["summarize", "diarize"], local_only=True)


def test_diarization_needs_packages_and_local_model_or_login(tmp_path: Path) -> None:
    config = MeetingNotesConfig()
    config.diarization.token_env = "MEETING_HF_TOKEN"
    with (
        patch("meeting_notes.preflight.version", side_effect=PackageNotFoundError("pyannote")),
        pytest.raises(JobError, match="uv sync --extra diarization"),
    ):
        check_dependencies(config, ["diarize"], local_only=False)
    with (
        patch("meeting_notes.preflight.version", return_value="1.0"),
        patch("meeting_notes.diarization.setup.resolve_hf_token", return_value=(None, None)) as hf,
    ):
        with pytest.raises(JobError, match="MEETING_HF_TOKEN"):
            check_dependencies(config, ["diarize"], local_only=False)
        hf.return_value = ("token", "environment")
        check_dependencies(config, ["diarize"], local_only=False)
        config.diarization.model_path = str(tmp_path)
        with pytest.raises(JobError, match=r"config\.yaml"):
            check_dependencies(config, ["diarize"], local_only=False)
        (tmp_path / "config.yaml").touch()
        hf.side_effect = AssertionError("Local model should not access token cache")
        check_dependencies(config, ["diarize"], local_only=False)


def test_rocm_requires_local_model_and_managed_worker(tmp_path: Path) -> None:
    config = MeetingNotesConfig()
    config.diarization.device = "rocm-hybrid"
    config.diarization.rocm_gpu_runtime_path = str(tmp_path / "worker")
    with pytest.raises(JobError, match="local model"):
        check_dependencies(config, ["diarize"], local_only=False)
    config.diarization.model_path = str(tmp_path)
    (tmp_path / "config.yaml").touch()
    with (
        patch("meeting_notes.preflight.version", side_effect=PackageNotFoundError("pyannote")),
        patch(
            "meeting_notes.diarization.acceleration.validate_runtime",
            side_effect=RocmRuntimeError("HIP unavailable"),
        ) as validate,
        pytest.raises(JobError, match="HIP unavailable"),
    ):
        check_dependencies(config, ["diarize"], local_only=False)
    validate.assert_called_once_with(tmp_path / "worker")


@pytest.mark.parametrize("backend", ["codex", "codex_cli", "mimo", "claude", "opencode"])
def test_local_only_rejects_remote_before_probing(backend: str) -> None:
    config = MeetingNotesConfig()
    config.summarization.backend = backend
    with (
        patch("subprocess.run", side_effect=AssertionError("unexpected provider probe")),
        pytest.raises(JobError, match="--local-only"),
    ):
        check_dependencies(config, ["summarize"], local_only=True)


def test_codex_uses_configured_cli_for_version_and_login() -> None:
    config = MeetingNotesConfig()
    config.summarization.backend = "codex_cli"
    config.summarization.codex.executable = "custom-codex"
    with patch("subprocess.run") as run:
        run.side_effect = [
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(returncode=1, stdout="", stderr=""),
        ]
        with pytest.raises(JobError, match="custom-codex login"):
            check_dependencies(config, ["summarize"], local_only=False)
        assert [call.args[0] for call in run.call_args_list] == [
            ["custom-codex", "--version"],
            ["custom-codex", "login", "status"],
        ]


def test_missing_provider_executable_fails_before_login() -> None:
    with (
        patch("subprocess.run", side_effect=FileNotFoundError) as run,
        pytest.raises(JobError, match=r"codex.*PATH"),
    ):
        check_dependencies(MeetingNotesConfig(), ["summarize"], local_only=False)
    assert run.call_count == 1


def test_local_command_checks_path_without_executing() -> None:
    config = MeetingNotesConfig()
    config.summarization.backend = "local_command"
    config.summarization.local_command.command = ["summarizer", "--stdin"]
    with (
        patch("subprocess.run", side_effect=AssertionError("summarizer was executed")),
        patch("shutil.which", return_value=None) as which,
        pytest.raises(JobError, match=r"summarizer.*not found"),
    ):
        check_dependencies(config, ["summarize"], local_only=True)
    which.assert_called_once_with("summarizer")


def test_lemonade_only_reads_health_and_inventory() -> None:
    config = MeetingNotesConfig()
    config.summarization.backend = "lemonade"
    options = config.summarization.lemonade
    options.base_url = "http://127.0.0.1:12345"
    request = httpx.Request("GET", options.base_url)
    ready = httpx.Response(200, request=request, json={"status": "ok"})
    missing = httpx.Response(200, request=request, json={"data": []})
    model = {"id": options.model_id, "downloaded": True}
    inventory = httpx.Response(200, request=request, json={"data": [model]})
    with (
        patch("httpx.post", side_effect=AssertionError("unexpected model operation")),
        patch("httpx.get") as get,
    ):
        get.side_effect = [httpx.ConnectError("offline"), ready, missing, ready, inventory]
        with pytest.raises(JobError, match="Start Lemonade Server"):
            check_dependencies(config, ["summarize"], local_only=True)
        with pytest.raises(JobError, match="not installed"):
            check_dependencies(config, ["summarize"], local_only=True)
        check_dependencies(config, ["summarize"], local_only=True)
        assert [call.args[0] for call in get.call_args_list[-2:]] == [
            f"{options.base_url}/v1/health",
            f"{options.base_url}/v1/models?show_all=true",
        ]


def test_disk_budget_counts_pcm_and_each_new_copy(tmp_path: Path) -> None:
    source = tmp_path / "meeting.mp3"
    source.write_bytes(bytes(1000))
    job = tmp_path / "data" / "job"
    config = MeetingNotesConfig()
    config.audio.output_channels = 2
    config.audio.output_codec = "pcm_s24le"
    # One second of stereo PCM at 16 kHz, plus two job copies and one input-side copy.
    with patch("shutil.disk_usage", return_value=SimpleNamespace(free=98_500)) as usage:
        with pytest.raises(JobError, match="Insufficient disk space"):
            check_disk_space(
                config, source, job, ["prepare", "finalize"], duration_seconds=1, copy_to_input=True
            )
        usage.assert_called_once_with(tmp_path)
        check_disk_space(config, source, job, ["prepare", "finalize"], duration_seconds=1)
    assert not job.exists()


def test_resuming_only_budgets_outstanding_copies(tmp_path: Path) -> None:
    source = tmp_path / "meeting.mp3"
    source.write_bytes(bytes(1000))
    job = tmp_path / "job"
    config = MeetingNotesConfig()
    with patch("shutil.disk_usage", return_value=SimpleNamespace(free=500)) as usage:
        with pytest.raises(JobError, match="1,000 bytes required"):
            check_disk_space(config, source, job, ["render"], duration_seconds=3600)
        (job / "source").mkdir(parents=True)
        (job / "source" / source.name).write_bytes(bytes(1000))
        config.project.copy_source_into_job = False
        with pytest.raises(JobError, match="1,000 bytes required"):
            check_disk_space(config, source, job, ["finalize"], duration_seconds=3600)
        config.naming.recording_mode = "none"
        check_disk_space(config, source, job, ["finalize"], duration_seconds=3600)
        assert usage.call_count == 2
