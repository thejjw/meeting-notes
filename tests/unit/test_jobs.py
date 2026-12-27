"""Tests for job directory management and stage tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from meeting_notes.errors import JobError
from meeting_notes.jobs import (
    compute_stage_fingerprint,
    create_job_dir,
    job_lock,
    job_path,
    load_manifest,
    make_job_slug,
    save_manifest,
    stage_is_stale,
    update_stage_status,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestJobSlug:
    """Test job slug generation."""

    def test_slug_contains_date(self, tmp_path: Path) -> None:
        source = tmp_path / "recording.m4a"
        source.write_bytes(b"fake audio data")
        slug = make_job_slug(source)
        assert slug.startswith("2026-") or slug.startswith("2025-")

    def test_slug_with_title_hint(self, tmp_path: Path) -> None:
        source = tmp_path / "recording.m4a"
        source.write_bytes(b"fake audio data")
        slug = make_job_slug(source, title_hint="Customer Review")
        assert "customer-review" in slug

    def test_slug_is_filesystem_safe(self, tmp_path: Path) -> None:
        source = tmp_path / "recording.m4a"
        source.write_bytes(b"fake audio data")
        slug = make_job_slug(source, title_hint="API Auth/Review & Planning!")
        assert "/" not in slug
        assert "\\" not in slug
        assert " " not in slug


class TestJobDirectory:
    """Test job directory creation."""

    def test_create_job_dir(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        job_dir = create_job_dir(data_dir, "2026-07-22-test-abc123")
        assert job_dir.exists()
        assert (job_dir / "source").exists()
        assert (job_dir / "audio").exists()
        assert (job_dir / "asr").exists()
        assert (job_dir / "diarization").exists()
        assert (job_dir / "transcript").exists()
        assert (job_dir / "summary").exists()
        assert (job_dir / "output").exists()
        assert (job_dir / "output" / "runs").exists()
        assert (job_dir / "logs").exists()

    def test_create_job_dir_resume(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        job_dir = create_job_dir(data_dir, "2026-07-22-test-abc123")
        # Create a marker file
        marker = job_dir / "marker.txt"
        marker.write_text("existing")

        (job_dir / "output" / "runs").rmdir()

        # Resume should reuse existing dir
        resumed = create_job_dir(data_dir, "2026-07-22-test-abc123", resume=True)
        assert resumed == job_dir
        assert marker.exists()
        assert (resumed / "output" / "runs").is_dir()

    def test_fresh_job_preserves_previous_runs(self, tmp_path: Path) -> None:
        base = job_path(tmp_path, "review", resume=False)
        assert not base.parent.exists()
        assert create_job_dir(tmp_path, "review", resume=False) == base
        for suffix in (2, 3):
            expected = base.with_name(f"review-{suffix}")
            assert job_path(tmp_path, "review", resume=False) == expected
            assert not expected.exists()
            assert create_job_dir(tmp_path, "review", resume=False) == expected
        assert job_path(tmp_path, "review", resume=True) == base

    def test_fresh_run_shares_recording_lock(self, tmp_path: Path) -> None:
        slug = make_job_slug(tmp_path / "meeting.m4a")
        canonical = create_job_dir(tmp_path, slug)
        with job_lock(canonical):
            fresh = create_job_dir(tmp_path, slug, resume=False)
            with pytest.raises(JobError, match="already locked"), job_lock(fresh):
                pytest.fail("A fresh run must not admit a concurrent writer")

    def test_job_lock_conflict_and_release(self, tmp_path: Path) -> None:
        job = tmp_path / "meetings" / "review"
        with job_lock(job):
            assert not job.exists()
            with pytest.raises(JobError, match="review"), job_lock(job):
                pytest.fail("A second writer acquired the job")
        with job_lock(job):
            assert create_job_dir(tmp_path, "review") == job


class TestManifest:
    """Test manifest loading and saving."""

    def test_load_manifest_creates_empty(self, tmp_path: Path) -> None:
        manifest = load_manifest(tmp_path)
        assert manifest["version"] == 1
        assert "stages" in manifest

    def test_save_and_load_manifest(self, tmp_path: Path) -> None:
        manifest = load_manifest(tmp_path)
        manifest["source"]["original_path"] = "/path/to/file.m4a"
        manifest["source"]["hash"] = "abc123"
        save_manifest(tmp_path, manifest)

        loaded = load_manifest(tmp_path)
        assert loaded["source"]["original_path"] == "/path/to/file.m4a"
        assert loaded["source"]["hash"] == "abc123"
        assert loaded["updated_at"] is not None

    def test_failed_replace_preserves_manifest(self, tmp_path: Path) -> None:
        original = load_manifest(tmp_path)
        save_manifest(tmp_path, original)
        changed = {**original, "artifacts": {"audio": "recording.wav"}}
        with (
            patch("meeting_notes.jobs.os.replace", side_effect=PermissionError),
            pytest.raises(PermissionError),
        ):
            save_manifest(tmp_path, changed)
        assert load_manifest(tmp_path) == original
        assert list(tmp_path.iterdir()) == [tmp_path / "manifest.json"]
        save_manifest(tmp_path, changed)
        assert load_manifest(tmp_path) == changed


class TestStageTracking:
    """Test stage status updates and fingerprinting."""

    def test_update_stage_status(self, tmp_path: Path) -> None:
        manifest = load_manifest(tmp_path)
        update_stage_status(manifest, "transcribe", "running")
        assert manifest["stages"]["transcribe"]["status"] == "running"
        assert manifest["stages"]["transcribe"]["started_at"] is not None

        update_stage_status(manifest, "transcribe", "completed", output_hash="xyz")
        assert manifest["stages"]["transcribe"]["status"] == "completed"
        assert manifest["stages"]["transcribe"]["ended_at"] is not None
        assert manifest["stages"]["transcribe"]["output_hash"] == "xyz"

    def test_stage_is_stale_when_not_completed(self) -> None:
        manifest = {"stages": {"transcribe": {"status": "running"}}}
        assert stage_is_stale(manifest, "transcribe", "fp1") is True

    def test_completed_without_fingerprint_is_stale(self) -> None:
        manifest = {"stages": {"transcribe": {"status": "completed"}}}
        assert stage_is_stale(manifest, "transcribe", "fp")

    def test_stage_is_stale_when_fingerprint_changes(self) -> None:
        manifest = {
            "stages": {
                "transcribe": {"status": "completed", "config_fingerprint": "old_fp"}
            }
        }
        assert stage_is_stale(manifest, "transcribe", "new_fp") is True

    def test_stage_is_fresh_when_fingerprint_matches(self) -> None:
        manifest = {
            "stages": {
                "transcribe": {"status": "completed", "config_fingerprint": "same_fp"}
            }
        }
        assert stage_is_stale(manifest, "transcribe", "same_fp") is False


class TestStageFingerprint:
    """Test stage fingerprint computation."""

    def test_config_values_not_key_order_affect_fingerprint(self) -> None:
        class Settings(BaseModel):
            languages: tuple[str, ...]
            threads: int

        settings = Settings(languages=("en",), threads=2)
        fp = compute_stage_fingerprint("src", settings)
        assert fp == compute_stage_fingerprint("src", {"threads": 2, "languages": ["en"]})
        settings.threads = 4
        assert fp != compute_stage_fingerprint("src", settings)

    def test_hash_roles_are_distinct(self) -> None:
        assert compute_stage_fingerprint("src", {}, model_hash="a") != compute_stage_fingerprint(
            "src", {}, prompt_hash="a"
        )

    def test_fingerprint_deterministic(self) -> None:
        fp1 = compute_stage_fingerprint("src_hash", None, model_hash="m1")
        fp2 = compute_stage_fingerprint("src_hash", None, model_hash="m1")
        assert fp1 == fp2

    def test_fingerprint_differs_with_model_change(self) -> None:
        fp1 = compute_stage_fingerprint("src_hash", None, model_hash="m1")
        fp2 = compute_stage_fingerprint("src_hash", None, model_hash="m2")
        assert fp1 != fp2

    def test_fingerprint_differs_with_glossary_change(self) -> None:
        fp1 = compute_stage_fingerprint("src_hash", None, glossary_hash="g1")
        fp2 = compute_stage_fingerprint("src_hash", None, glossary_hash="g2")
        assert fp1 != fp2
