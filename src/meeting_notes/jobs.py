"""Job directory management and stage tracking."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import structlog
from pydantic import BaseModel

from meeting_notes.errors import JobError
from meeting_notes.json_types import is_dict

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

log = structlog.get_logger()

# Allowed characters for job slug (keep it filesystem-safe)
_SLUG_PATTERN = re.compile(r"[^a-z0-9\-]")


def _file_hash(path: Path, chunk_size: int = 8192) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()[:16]


def _text_hash(text: str) -> str:
    """Compute SHA-256 hash of text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    """Compute the full SHA-256 hex digest of a file's contents.

    Used for staleness fingerprints on editable sidecar files (speaker maps,
    clarification answers), which need the full digest rather than the
    truncated slug hash above.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to a file atomically via a temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def make_job_slug(source_path: Path, title_hint: str | None = None) -> str:
    """Create a filesystem-safe job slug from source path and optional title.

    Format: YYYY-MM-DD-<short-slug>-<hash>
    Uses source file modification date for consistency across runs.
    """
    # Use source file's modification date for consistent slugs
    if source_path.exists():
        mtime = source_path.stat().st_mtime
        from datetime import datetime as dt
        date_str = dt.fromtimestamp(mtime).strftime("%Y-%m-%d")
    else:
        now = datetime.now(UTC)
        date_str = now.strftime("%Y-%m-%d")

    if title_hint:
        slug_part = _SLUG_PATTERN.sub("-", title_hint.lower().strip())[:40]
        slug_part = re.sub(r"-+", "-", slug_part).strip("-")
    else:
        stem = source_path.stem[:30]
        slug_part = _SLUG_PATTERN.sub("-", stem.lower().strip())[:40]
        slug_part = re.sub(r"-+", "-", slug_part).strip("-")

    path_hash = _file_hash(source_path) if source_path.exists() else _text_hash(str(source_path))

    return f"{date_str}-{slug_part}-{path_hash}"


@contextmanager
def job_lock(job_dir: Path) -> Generator[None, None, None]:
    """Exclusively lock a job without creating it or waiting for another writer."""
    job_dir = job_dir.resolve()
    # Fresh runs append a counter to the recording slug while process holds
    # the unsuffixed lock. Review and cleanup must use that same lock.
    name = re.sub(r"(?<=-[0-9a-f]{16})-(?:[2-9]|[1-9]\d+)$", "", job_dir.name)
    path = job_dir.parent / ".locks" / f"{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never unlink the file: contenders must always lock the same underlying file.
    # Closing the handle releases the lock, including on process termination.
    with path.open("a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            raise JobError(f"Job is already locked: {job_dir}") from exc
        yield


def locked_job[**P, R](operation: Callable[P, R]) -> Callable[P, R]:
    """Serialize a writer whose first argument is named job_dir."""

    @wraps(operation)
    def locked(*args: P.args, **kwargs: P.kwargs) -> R:
        job_dir = cast("str | Path", args[0] if args else kwargs["job_dir"])
        with job_lock(Path(job_dir)):
            return operation(*args, **kwargs)

    return locked


def job_path(data_dir: Path, slug: str, *, resume: bool) -> Path:
    """Resolve the standard or first unused job path without creating it."""
    base = data_dir / "meetings" / slug
    if resume:
        return base
    candidate = base
    suffix = 2
    while candidate.exists(follow_symlinks=False):
        candidate = base.with_name(f"{slug}-{suffix}")
        suffix += 1
    return candidate


def create_job_dir(data_dir: Path, slug: str, *, resume: bool = True) -> Path:
    """Create or restore a job directory with standard subdirectories."""
    job_dir = job_path(data_dir, slug, resume=resume)
    resuming = resume and job_dir.exists()
    job_dir.mkdir(parents=True, exist_ok=resume)

    # Create all subdirectories
    subdirs = [
        "source",
        "audio",
        "audio/chunks",
        "asr",
        "diarization",
        "transcript",
        "summary",
        "output",
        "output/finalized",
        "output/runs",
        "logs",
    ]
    for sub in subdirs:
        (job_dir / sub).mkdir(parents=True, exist_ok=True)

    log.info("job.resuming" if resuming else "job.created", job_dir=str(job_dir))
    return job_dir


def _empty_manifest() -> dict[str, Any]:
    """Create an empty manifest structure."""
    now = datetime.now(UTC).isoformat()
    return {
        "version": 1,
        "created_at": now,
        "updated_at": now,
        "source": {
            "original_path": None,
            "original_filename": None,
            "hash": None,
        },
        "stages": {},
        "config_fingerprint": None,
        "artifacts": {},
    }


def load_manifest(job_dir: Path, *, required: bool = False) -> dict[str, Any]:
    """Load a job or provide an empty manifest only when creating a new one."""
    manifest_path = job_dir / "manifest.json"
    if not manifest_path.exists():
        if required:
            raise JobError(f"No manifest in {job_dir}. Select a job directory from 'jobs list'.")
        return _empty_manifest()
    try:
        with manifest_path.open(encoding="utf-8") as stream:
            manifest: object = json.load(stream)
    except ValueError as error:
        raise JobError(f"Unreadable manifest in {job_dir}. Restore a valid manifest.") from error
    if (
        not is_dict(manifest)
        or not is_dict(manifest.get("source"))
        or not is_dict(manifest.get("stages"))
        or any(not is_dict(item) for item in manifest["stages"].values())
    ):
        raise JobError(f"Invalid job manifest in {job_dir}. Restore a valid manifest.")
    return manifest


def save_manifest(job_dir: Path, manifest: dict[str, Any]) -> None:
    """Atomically save manifest to disk."""
    manifest["updated_at"] = datetime.now(UTC).isoformat()
    atomic_write_text(job_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))


def update_stage_status(
    manifest: dict[str, Any],
    stage_name: str,
    status: str,
    *,
    config_fingerprint: str | None = None,
    tool_version: str | None = None,
    input_hash: str | None = None,
    output_hash: str | None = None,
    error: str | None = None,
) -> None:
    """Update a stage's status in the manifest."""
    now = datetime.now(UTC).isoformat()
    stages = manifest.setdefault("stages", {})
    stage = stages.setdefault(stage_name, {})

    stage["status"] = status
    if status in {"running", "completed", "skipped"} and error is None:
        stage.pop("error", None)

    if status == "running":
        stage["started_at"] = now
        stage["ended_at"] = None
    elif status in ("completed", "failed", "skipped", "cancelled"):
        stage["ended_at"] = now

    if config_fingerprint:
        stage["config_fingerprint"] = config_fingerprint
    if tool_version:
        stage["tool_version"] = tool_version
    if input_hash:
        stage["input_hash"] = input_hash
    if output_hash:
        stage["output_hash"] = output_hash
    if error:
        stage["error"] = error


def compute_stage_fingerprint(
    source_hash: str,
    config: Any,
    model_hash: str = "",
    glossary_hash: str = "",
    prompt_hash: str = "",
) -> str:
    """Compute a fingerprint for a pipeline stage based on inputs.

    Used to determine if a stage needs re-running when config changes.
    """
    if isinstance(config, BaseModel):
        config = config.model_dump(mode="json")
    parts = (source_hash, config, model_hash, glossary_hash, prompt_hash)
    return _text_hash(json.dumps(parts, sort_keys=True, separators=(",", ":")))


def stage_is_stale(manifest: dict[str, Any], stage_name: str, current_fingerprint: str) -> bool:
    """Check if a stage needs re-running based on fingerprint change."""
    stages = manifest.get("stages", {})
    stage = stages.get(stage_name, {})
    saved_fp = stage.get("config_fingerprint", "")
    saved_status = stage.get("status", "")

    if saved_status != "completed":
        return True
    return not saved_fp or saved_fp != current_fingerprint
