"""Process command planning and restart behavior without installed ML backends."""

from __future__ import annotations

import json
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
from meeting_notes.jobs import job_lock, load_manifest, make_job_slug, save_manifest
from meeting_notes.summarization.adapters import SummaryResult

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


@pytest.mark.parametrize(
    ("artifact", "stage", "calls"),
    [
        ("audio/normalized.wav", "prepare", 2),
        ("asr/transcript.raw.json", "transcribe", 2),
        ("transcript/transcript.merged.json", "merge", 1),
    ],
)
def test_resume_repairs_same_size_corruption(
    recording: Path, backend: Mock, artifact: str, stage: str, calls: int
) -> None:
    _run(recording)
    path = _job(recording) / artifact
    original = path.read_bytes()
    damaged = b"!" + original[1:]
    path.write_bytes(damaged)
    preview = _run(recording, "--dry-run")
    assert f"Run {stage}: checksum mismatch" in preview
    if stage != "prepare":
        assert "Reuse prepare: inputs and checksums match" in preview
    if stage != "merge":
        assert f"Run merge: rerunning after {stage}" in preview
        assert "checksum mismatch" in _run(recording, "--from", "merge", success=False)
    assert path.read_bytes() == damaged
    _run(recording)
    assert path.read_bytes() == original
    assert backend.transcribe.call_count == calls
    assert "up to date" in _run(recording)


def test_subtitle_only_export_still_supports_resume(recording: Path, backend: Mock) -> None:
    profile = recording.parent / "subtitles.yaml"
    profile.write_text("asr: {output_formats: [srt]}", encoding="utf-8")
    args = ("--profile", str(profile))
    _run(recording, *args)
    job = _job(recording)
    assert (job / "transcript/transcript.merged.json").is_file()
    assert "requested by --force-stage" in _run(
        recording, *args, "--dry-run", "--force-stage", "merge"
    )
    (job / "asr/transcript.srt").unlink()
    assert "missing output: transcript.srt" in _run(recording, *args, "--dry-run")
    _run(recording, *args)
    assert (job / "asr/transcript.srt").is_file()
    assert backend.transcribe.call_count == 2


def test_legacy_checkpoints_require_explicit_trust(recording: Path, backend: Mock) -> None:
    _run(recording)
    job = _job(recording)
    manifest = load_manifest(job)
    for stage in manifest["stages"].values():
        stage.pop("output_sha256", None)
    save_manifest(job, manifest)
    assert "no verified checkpoint" in _run(recording, "--dry-run")
    assert "legacy outputs trusted" in _run(recording, "--from", "merge")
    assert backend.transcribe.call_count == 1


def test_repair_publication_without_repeating_summary(
    recording: Path, backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = recording.parent / "publish.yaml"
    profile.write_text("summarization: {enabled: true}", encoding="utf-8")
    generate = Mock(
        return_value=SummaryResult(
            backend="codex", data={"title": "Budget", "short_title": "budget"}
        )
    )
    monkeypatch.setattr(pipeline, "_generate_summary_result", generate)
    monkeypatch.setattr(pipeline, "check_dependencies", lambda *args, **kwargs: None)
    args = ("--profile", str(profile), "--finalize-names")
    _run(recording, *args)
    job = _job(recording)
    first = load_manifest(job)["finalized"]
    from pathlib import Path

    published = next(Path(p) for p in first["managed_paths"] if p.endswith(".md"))
    published.write_text("corrupt", encoding="utf-8")
    assert "Run finalize: checksum mismatch" in _run(recording, *args, "--dry-run")
    _run(recording, *args)
    assert load_manifest(job)["finalized"]["generation_id"] != first["generation_id"]
    (job / "output/summary.json").write_text("{}", encoding="utf-8")
    assert "Run render: checksum mismatch" in _run(recording, *args, "--dry-run")
    _run(recording, *args)
    assert "budget" in (job / "output/summary.json").read_text(encoding="utf-8")
    generate.assert_called_once()
    backend.transcribe.assert_called_once()


def test_dry_run_json_and_verbose_streams(recording: Path) -> None:
    runner = CliRunner()
    args = ["process", str(recording), "--json"]
    invalid = runner.invoke(app, args)
    assert invalid.exit_code == 2 and "--dry-run" in invalid.stderr
    assert not invalid.stdout
    result = runner.invoke(app, [*args, "--dry-run", "-v"])
    payload = json.loads(result.stdout)
    assert payload["job_dir"] == str(_job(recording))
    assert payload["copy_source"] is True
    assert [s["stage"] for s in payload["stages"]] == ["prepare", "transcribe", "merge"]
    assert all(s["action"] == "run" and s["reason"] for s in payload["stages"])
    assert "Config:" in result.stderr and "Backend:" in result.stderr
    assert not _job(recording).parent.exists()


def test_cache_hit_repairs_stored_recording_only(recording: Path, backend: Mock) -> None:
    _run(recording)
    copy = _job(recording) / "source" / recording.name
    copy.write_bytes(b"damaged!!")
    preview = json.loads(_run(recording, "--dry-run", "--json"))
    assert preview["copy_source"] is True
    assert all(s["action"] == "reuse" for s in preview["stages"])
    assert copy.read_bytes() == b"damaged!!"
    _run(recording)
    assert copy.read_bytes() == recording.read_bytes()
    copy.unlink()
    _run(recording)
    assert copy.read_bytes() == recording.read_bytes()
    backend.transcribe.assert_called_once()


def test_jobs_retry_numbered_failure_and_inspect_status(recording: Path, backend: Mock) -> None:
    runner = CliRunner()
    assert json.loads(runner.invoke(app, ["jobs", "list", "--json"]).stdout) == []
    _run(recording)
    original = _job(recording)
    checkpoint = (original / "manifest.json").read_bytes()
    backend.transcribe.side_effect = RuntimeError("backend stopped")
    message = _run(recording, "--no-resume", "--verbose", success=False)
    assert "jobs retry" in message and "RuntimeError during transcribe" in message
    numbered = original.with_name(original.name + "-2")
    rows = json.loads(runner.invoke(app, ["jobs", "list", "--json"]).stdout)
    assert {row["job_dir"]: row["status"] for row in rows} == {
        str(original): "completed",
        str(numbered): "failed",
    }
    status = ["jobs", "status", str(numbered), "--json"]
    assert json.loads(runner.invoke(app, status).stdout)["stages"]["transcribe"] == "failed"
    retry = ["jobs", "retry", str(numbered)]
    preview = runner.invoke(app, [*retry, "--dry-run", "--json"])
    assert json.loads(preview.stdout)["stages"][0]["action"] == "reuse"
    backend.transcribe.side_effect = None
    result = runner.invoke(app, retry)
    assert result.exit_code == 0, result.output
    assert json.loads(runner.invoke(app, status).stdout)["status"] == "completed"
    assert (original / "manifest.json").read_bytes() == checkpoint
    assert backend.transcribe.call_count == 3


def test_retry_refuses_changed_source_and_uses_verified_backup(
    recording: Path, backend: Mock
) -> None:
    _run(recording)
    job = _job(recording)
    args = ["jobs", "retry", str(job)]
    runner = CliRunner()
    recording.write_bytes(b"different")
    refused = runner.invoke(app, args)
    assert refused.exit_code == 1 and "does not match" in refused.stderr
    recording.unlink()
    (job / "transcript/transcript.merged.json").unlink()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert (job / "transcript/transcript.merged.json").is_file()
    assert load_manifest(job)["source"]["original_path"] == str(recording)
    (job / "source" / recording.name).unlink()
    assert runner.invoke(app, args).exit_code == 1
    backend.transcribe.assert_called_once()


def test_jobs_report_invalid_manifest_without_hiding_good_jobs(
    recording: Path, backend: Mock
) -> None:
    _run(recording)
    job = _job(recording)
    broken = job.parent / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(app, ["jobs", "list", "--json"])
    assert {row["status"] for row in json.loads(result.stdout)} == {"unreadable", "completed"}
    assert "Unreadable manifest" in result.stderr
    for command in ("status", "retry"):
        result = runner.invoke(app, ["jobs", command, str(broken)])
        assert result.exit_code == 1 and "Unreadable manifest" in result.stderr
    backend.transcribe.assert_called_once()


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
