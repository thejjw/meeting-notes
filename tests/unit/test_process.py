"""Process command planning and restart behavior without installed ML backends."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from meeting_notes import pipeline
from meeting_notes.asr.base import ASRReadiness, ASRResult, ASRSegment
from meeting_notes.audio.inspect import MediaInfo
from meeting_notes.cli import app
from meeting_notes.config import MeetingNotesConfig, save_config
from meeting_notes.errors import JobError
from meeting_notes.jobs import job_lock, load_manifest, make_job_slug

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use an isolated config and no host credentials or audio tools."""
    monkeypatch.chdir(tmp_path)
    config = MeetingNotesConfig()
    config.setup.completed = True
    config.diarization.enabled = False
    config.summarization.enabled = False
    config.vad.enabled = False
    path = tmp_path / "config.yaml"
    save_config(config, path)
    monkeypatch.setenv("MEETING_NOTES_CONFIG", str(path))
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"recording")
    return source


def _job(source: Path) -> Path:
    return source.parent / "data" / "meetings" / make_job_slug(source)


def _run(source: Path, *args: str, success: bool = True) -> str:
    result = CliRunner().invoke(app, ["process", str(source), *args])
    if success:
        assert result.exit_code == 0, (result.output, result.exception)
    else:
        assert result.exit_code != 0, result.output
    return result.output


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace only external media tools and ASR; use real stages and files."""
    configured = Mock(runtime_identity={}, transcribe_kwargs={"threads": 1})
    configured.check_readiness.return_value = ASRReadiness(True, "ready")
    configured.backend.transcribe.return_value = ASRResult(
        segments=[ASRSegment("seg-000000", 0, 1, "opening")], duration=1
    )
    monkeypatch.setattr(pipeline, "get_configured_backend", lambda config: configured)
    monkeypatch.setattr(pipeline, "_check_tools", lambda config: None)
    monkeypatch.setattr(
        pipeline, "inspect_media", lambda source, **kw: MediaInfo(str(source), duration_seconds=1)
    )
    monkeypatch.setattr(
        pipeline, "normalize_audio", lambda src, dst, **kw: dst.write_bytes(src.read_bytes())
    )
    return configured.backend


def test_preview_profiles_and_finalization_are_transient(recording: Path) -> None:
    config = recording.parent / "config.yaml"
    original = config.read_bytes()
    profile = recording.parent / "minutes.yaml"
    profile.write_text("asr: {language: en}\nsummarization: {enabled: true}\n", encoding="utf-8")
    args = ("--profile", str(profile), "--dry-run")
    preview = _run(recording, *args, "--no-finalize-names")
    assert "Language: en" in preview and "summarize" in preview and "finalize" not in preview
    assert "finalize" in _run(recording, *args, "--finalize-names")
    assert "Device: cpu" in _run(recording, "--profile", "safe-cpu", "--dry-run")
    assert config.read_bytes() == original
    assert not (recording.parent / "data").exists()


@pytest.mark.parametrize(
    "args",
    [
        ("--from", "typo"),
        ("--from", "diarize"),
        ("--force-stage", "summarize"),
        ("--from", "merge", "--force-stage", "prepare"),
        ("--from", "merge"),
        ("--profile", "absent-profile"),
    ],
)
def test_invalid_plan_never_starts_processing(recording: Path, args: tuple[str, ...]) -> None:
    error = _run(recording, *args, success=False)
    assert any(word in error for word in ("Invalid", "Cannot start", "either", "Unknown profile"))
    assert not _job(recording).exists()


def test_resume_and_fresh_job_overrides(recording: Path, backend: Mock) -> None:
    _run(recording)
    job = _job(recording)
    original = (job / "manifest.json").read_bytes()
    assert (job / "transcript/transcript.merged.json").is_file()
    assert "up to date" in _run(recording, "--dry-run")
    assert "up to date" in _run(recording)
    assert (job / "manifest.json").read_bytes() == original
    assert backend.transcribe.call_count == 1
    _run(recording, "--no-resume")
    assert (job.with_name(job.name + "-2") / "manifest.json").exists()
    assert (job / "manifest.json").read_bytes() == original
    profile = recording.parent / "fresh.yaml"
    profile.write_text("project: {resume: false}\n", encoding="utf-8")
    assert "up to date" in _run(recording, "--profile", str(profile), "--resume")
    assert backend.transcribe.call_count == 2


def test_failed_transcription_resumes_without_normalizing_again(
    recording: Path, backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend.transcribe.side_effect = RuntimeError("interrupted")
    assert "interrupted" in _run(recording, success=False)
    job = _job(recording)
    failed = load_manifest(job)["stages"]
    assert failed["prepare"]["status"] == "completed"
    assert failed["transcribe"]["status"] == "failed"
    monkeypatch.setattr(pipeline, "normalize_audio", Mock(side_effect=AssertionError))
    backend.transcribe.side_effect = None
    _run(recording)
    stages = load_manifest(job)["stages"]
    assert stages["prepare"] == failed["prepare"]
    assert stages["merge"]["status"] == "completed"
    assert "error" not in stages["transcribe"]


def test_force_invalidation_and_missing_output(recording: Path, backend: Mock) -> None:
    _run(recording)
    job = _job(recording)
    before = load_manifest(job)["stages"]
    backend.transcribe.side_effect = RuntimeError("stopped")
    _run(recording, "--force-stage", "transcribe", success=False)
    after = load_manifest(job)["stages"]
    assert after["prepare"] == before["prepare"]
    assert after["merge"]["status"] == "pending"
    backend.transcribe.side_effect = None
    _run(recording, "--from", "transcribe")
    (job / "asr/transcript.raw.json").unlink()
    _run(recording)
    assert (job / "asr/transcript.raw.json").is_file()
    assert backend.transcribe.call_count == 4
    profile = recording.parent / "english.yaml"
    profile.write_text("asr: {language: en}", encoding="utf-8")
    _run(recording, "--profile", str(profile))
    assert backend.transcribe.call_count == 5
    assert load_manifest(job)["stages"]["prepare"] == before["prepare"]


def test_busy_job_and_preflight_failure_leave_no_recording(
    recording: Path, backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job(recording)
    with job_lock(job):
        assert "locked" in _run(recording, "--no-resume", success=False)
    monkeypatch.setattr(pipeline, "check_disk_space", Mock(side_effect=JobError("disk full")))
    assert "disk full" in _run(recording, success=False)
    assert not job.exists()
    backend.transcribe.assert_not_called()
