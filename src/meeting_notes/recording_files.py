"""Verified job recordings and non-destructive exports beside the input."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path

from meeting_notes.errors import JobError
from meeting_notes.jobs import file_sha256


def _reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise JobError(f"Refusing to follow a symlink or junction: {path}")


def _check_storage(stored: Path) -> None:
    # The configured data root may itself be mounted elsewhere, but the job and
    # its source directory must not redirect writes outside that root.
    _reject_link(stored.parent.parent)
    _reject_link(stored.parent)
    _reject_link(stored)
    if stored.exists() and not stored.is_file():
        raise JobError(f"Stored recording is not a regular file: {stored}")


def recording_needs_copy(source: Path, stored: Path, source_hash: str) -> bool:
    """Check reuse without creating job directories or rehashing the input."""
    _check_storage(stored)
    return (
        not stored.is_file()
        or stored.stat().st_size != source.stat().st_size
        or file_sha256(stored)[:16] != source_hash
    )


def verify_recording(path: Path, source_hash: str) -> None:
    """Require the recording selected for publication to match the job input."""
    _reject_link(path.parent)
    _reject_link(path)
    if not path.is_file() or file_sha256(path)[:16] != source_hash:
        raise JobError(f"Recording is missing or no longer matches the source hash: {path}")


def copy_recording(source: Path, stored: Path, source_hash: str) -> None:
    """Replace the stored recording only after verifying the staged bytes."""
    _check_storage(stored)
    stored.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    with ExitStack() as cleanup:
        with (
            source.open("rb") as stream,
            tempfile.NamedTemporaryFile(dir=stored.parent, delete=False) as output,
        ):
            temporary = Path(output.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            shutil.copyfileobj(stream, output, length=1024 * 1024)
        verify_recording(temporary, source_hash)
        after = source.stat()
        if (
            not os.path.samestat(before, after)
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
        ):
            raise JobError(f"Source recording changed during copy: {source}")
        # Date-based naming and retry fingerprints use the original modification time.
        os.utime(temporary, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(temporary, stored)
        cleanup.pop_all()


def _remove_created(path: Path, original: os.stat_result) -> None:
    # Never delete another writer's replacement or recursively remove its files.
    with suppress(OSError):
        if os.path.samestat(path.lstat(), original):
            if path.is_dir():
                path.rmdir()
            else:
                path.unlink()


def _export_file(source: Path, target: Path, rollback: ExitStack) -> Path:
    candidate = target
    number = 1
    with source.open("rb") as stream:
        while True:
            try:
                output = candidate.open("xb")
            except (FileExistsError, PermissionError, IsADirectoryError):
                # Windows may report access denied for an existing directory.
                if not candidate.exists(follow_symlinks=False):
                    raise
                number += 1
                candidate = target.with_name(f"{target.stem}_{number:02d}{target.suffix}")
                continue
            with output:
                rollback.callback(_remove_created, candidate, os.fstat(output.fileno()))
                shutil.copyfileobj(stream, output, length=1024 * 1024)
            return candidate


def _export_directory(
    generation: Path, destination: Path, rollback: ExitStack, exported: list[str]
) -> None:
    _reject_link(destination)
    if not destination.is_dir():
        destination.mkdir()
        rollback.callback(_remove_created, destination, destination.lstat())
    for source in sorted(generation.iterdir()):
        _reject_link(source)
        target = destination / source.name
        if source.is_dir():
            _export_directory(source, target, rollback, exported)
        elif source.is_file():
            exported.append(str(_export_file(source, target, rollback)))
        else:
            raise JobError(f"Not a regular publication file: {source}")


def export_generation(generation: Path, destination: Path) -> list[str]:
    """Copy a generation without overwriting input files, returning actual paths."""
    _reject_link(generation)
    if destination.resolve().is_relative_to(generation.resolve()):
        raise JobError(f"Cannot export into the publication itself: {destination}")
    exported: list[str] = []
    with ExitStack() as rollback:
        _export_directory(generation, destination, rollback, exported)
        rollback.pop_all()
    return exported
