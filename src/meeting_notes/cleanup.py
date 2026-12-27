"""Safe cleanup of completed meeting jobs."""

from __future__ import annotations

import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from meeting_notes.errors import JobError
from meeting_notes.jobs import file_sha256, job_lock, load_manifest

console = Console(stderr=True)

_GENERATION_ID = re.compile(r"^\d{8}T\d{12,}Z$")
_MINUTES_SUFFIX = "_meeting-notes.md"
_TRANSCRIPT_SUFFIX = "_transcript.md"
_DEFAULT_ARTIFACTS = ("asr", "diarization", "transcript", "summary", "output", "logs")
_ALLOWED_ARTIFACTS = (*_DEFAULT_ARTIFACTS, "audio")


class CleanupError(RuntimeError):
    """Raised when a cleanup cannot be completed safely."""


@dataclass(frozen=True)
class FinalDeliverables:
    """The three files retained by final-only cleanup."""

    recording: Path
    minutes: Path
    transcript: Path

    def items(self) -> tuple[tuple[str, Path], ...]:
        return (
            ("recording", self.recording),
            ("meeting notes", self.minutes),
            ("transcript", self.transcript),
        )


def _reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise CleanupError(f"Refusing to clean through a symlink or junction: {path}")


def _read_manifest(job_dir: Path) -> dict[str, Any]:
    manifest_path = job_dir / "manifest.json"
    _reject_link(manifest_path)
    if not manifest_path.is_file():
        raise CleanupError(f"Job manifest not found: {manifest_path}")
    try:
        manifest = load_manifest(job_dir, required=True)
    except JobError as error:
        raise CleanupError(str(error)) from error
    if type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise CleanupError("Missing or unsupported job manifest version.")
    filename = manifest["source"].get("original_filename")
    if (
        not isinstance(filename, str)
        or filename in {"", ".", ".."}
        or Path(filename).name != filename
        or "\x00" in filename
    ):
        raise CleanupError("Invalid source filename in job manifest.")
    return manifest


def _generation_ids(manifest: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    finalized = manifest.get("finalized")
    if isinstance(finalized, dict):
        finalized_data = cast("dict[str, Any]", finalized)
        generation_id = finalized_data.get("generation_id")
        if isinstance(generation_id, str):
            ids.append(generation_id)
    for key in ("speaker_publications", "clarification_publications"):
        publications = manifest.get(key)
        if isinstance(publications, dict):
            publication_data = cast("dict[str, Any]", publications)
            active = publication_data.get("active_generation")
            if isinstance(active, str):
                ids.append(active)
    if not ids:
        raise CleanupError("The manifest does not contain a finalized publication.")
    invalid = sorted({item for item in ids if not _GENERATION_ID.fullmatch(item)})
    if invalid:
        raise CleanupError(f"Unsafe publication generation ID in manifest: {invalid[0]}")
    return ids


def _one_file(paths: list[Path], label: str, generation: Path) -> Path:
    if len(paths) != 1:
        raise CleanupError(
            f"Expected exactly one {label} in {generation}, found {len(paths)}."
        )
    path = paths[0]
    if path.is_symlink() or not path.is_file():
        raise CleanupError(f"The selected {label} is not a regular file: {path}")
    return path


def _source_recording(job_dir: Path, manifest: dict[str, Any]) -> Path | None:
    source_data = cast("dict[str, Any]", manifest["source"])
    candidate = job_dir / "source" / source_data["original_filename"]
    _reject_link(candidate.parent)
    _reject_link(candidate)
    if candidate.is_file():
        return candidate
    finalized_path = source_data.get("finalized_path")
    if isinstance(finalized_path, str) and finalized_path:
        candidate = Path(finalized_path).expanduser()
        if candidate.is_file():
            return candidate
    return None


def resolve_final_deliverables(job_dir: Path) -> FinalDeliverables:
    """Resolve the newest finalized recording, notes, and Markdown transcript."""
    job_dir = _validate_job_path(job_dir)
    manifest = _read_manifest(job_dir)
    generation_id = max(_generation_ids(manifest))
    generation = job_dir / "output" / "finalized" / generation_id
    for path in (generation.parent.parent, generation.parent, generation):
        _reject_link(path)
    if not generation.is_dir():
        raise CleanupError(f"Newest finalized publication is missing: {generation}")

    top_level = [path for path in generation.iterdir() if path.is_file()]
    minutes = _one_file(
        [path for path in top_level if path.name.endswith(_MINUTES_SUFFIX)],
        "Markdown meeting-notes file",
        generation,
    )
    transcript = _one_file(
        [path for path in top_level if path.name.endswith(_TRANSCRIPT_SUFFIX)],
        "Markdown transcript file",
        generation,
    )
    recordings = [
        path
        for path in top_level
        if path not in {minutes, transcript} and path.suffix.lower() != ".md"
    ]
    if len(recordings) == 1:
        recording = _one_file(recordings, "recording", generation)
    elif len(recordings) > 1:
        raise CleanupError(
            f"Expected at most one recording in {generation}, found {len(recordings)}."
        )
    else:
        recording = _source_recording(job_dir, manifest)
        if recording is None:
            raise CleanupError("No finalized or manifest-tracked source recording was found.")
        if recording.is_symlink():
            raise CleanupError(f"The selected recording is a symlink: {recording}")

    return FinalDeliverables(recording, minutes, transcript)


def _already_compact(job_dir: Path) -> bool:
    entries = list(job_dir.iterdir())
    if len(entries) != 3 or any(not path.is_file() or path.is_symlink() for path in entries):
        return False
    names = [path.name for path in entries]
    return (
        sum(name.endswith(_MINUTES_SUFFIX) for name in names) == 1
        and sum(name.endswith(_TRANSCRIPT_SUFFIX) for name in names) == 1
        and sum(not name.endswith(".md") for name in names) == 1
    )


def _validate_job_path(job_dir: Path) -> Path:
    absolute = job_dir.absolute()
    for path in (*reversed(absolute.parents), absolute):
        _reject_link(path)
    resolved = job_dir.resolve()
    if not resolved.is_dir():
        raise CleanupError(f"Job directory not found: {resolved}")
    if resolved.parent == resolved:
        raise CleanupError("Refusing to clean a filesystem root.")
    if resolved.name.casefold() == ".locks":
        raise CleanupError("Refusing to clean the job lock directory.")
    _reject_link(resolved.parent / ".locks")
    return resolved


@dataclass(frozen=True)
class _CleanupPlan:
    roots: tuple[Path, ...]
    removals: list[Path]
    deliverables: FinalDeliverables | None


def _plan(job: Path, artifacts: tuple[str, ...] | None) -> _CleanupPlan:
    deliverables = None
    if artifacts is None:
        deliverables = resolve_final_deliverables(job)
        roots = tuple(sorted(job.iterdir()))
    else:
        _read_manifest(job)
        roots = tuple(
            job / name for name in artifacts if (job / name).exists(follow_symlinks=False)
        )

    # Check before descending: a recursive glob may follow Windows junctions.
    removals: list[Path] = []
    pending = list(roots)
    while pending:
        path = pending.pop()
        _reject_link(path)
        if path.is_dir():
            pending.extend(path.iterdir())
        elif artifacts is not None and path.parent == job:
            raise CleanupError(f"Expected an artifact directory: {path}")
        removals.append(path)
    removals.sort()
    return _CleanupPlan(roots, removals, deliverables)


def _show_preview(job_dir: Path, plan: _CleanupPlan) -> None:
    if plan.deliverables:
        console.print("[bold]Final-only cleanup preview[/bold]")
        console.print("\n[green]Retain in job root:[/green]")
        for label, source in plan.deliverables.items():
            console.print(f"  {label}: {source} -> {job_dir / source.name}", markup=False)
    else:
        console.print("[bold]Artifact cleanup preview[/bold]")
    console.print(f"Job: {job_dir}", markup=False)
    console.print("\n[red]Remove from the current job:[/red]")
    for path in plan.removals:
        console.print(f"  {path.relative_to(job_dir)}", markup=False)
    if not plan.removals:
        console.print("  No matching artifacts.")


def _copy_and_verify(deliverables: FinalDeliverables, staging: Path) -> None:
    staging.mkdir()
    names: set[str] = set()
    for label, source in deliverables.items():
        if source.name in names:
            raise CleanupError(f"Retained filenames collide at {source.name!r}.")
        names.add(source.name)
        target = staging / source.name
        try:
            shutil.copy2(source, target)
        except OSError as error:
            raise CleanupError(f"Could not stage {label}: {error}") from error
        if source.stat().st_size != target.stat().st_size:
            raise CleanupError(f"Size verification failed while staging {label}.")
        if file_sha256(source) != file_sha256(target):
            raise CleanupError(f"SHA-256 verification failed while staging {label}.")


def run_artifact_cleanup(
    job_dir: str, stage: str | None = None, yes: bool = False, dry_run: bool = False
) -> None:
    """Remove only known derived directories, preserving the source and manifest."""
    if stage is not None and stage not in _ALLOWED_ARTIFACTS:
        choices = ", ".join(_ALLOWED_ARTIFACTS)
        raise CleanupError(f"Invalid cleanup stage. Choose one of: {choices}.")
    artifacts = _DEFAULT_ARTIFACTS if stage is None else (stage,)
    _cleanup(_validate_job_path(Path(job_dir)), artifacts, yes=yes, dry_run=dry_run)


def run_final_only_cleanup(job_dir: str, *, yes: bool = False, dry_run: bool = False) -> None:
    """Flatten a completed job to its recording, meeting notes, and transcript."""
    job_path = _validate_job_path(Path(job_dir))
    if _already_compact(job_path):
        console.print("[green]Job is already reduced to the three final files.[/green]")
        return
    _cleanup(job_path, None, yes=yes, dry_run=dry_run)


def _cleanup(job: Path, artifacts: tuple[str, ...] | None, *, yes: bool, dry_run: bool) -> None:
    plan = _plan(job, artifacts)
    _show_preview(job, plan)
    if dry_run:
        console.print("\n[yellow]Dry run only; no files were changed.[/yellow]")
        return
    if not plan.removals:
        return
    prompt = (
        "Replace this job with only the three final files?"
        if plan.deliverables
        else "Delete the listed artifacts?"
    )
    if not yes and not typer.confirm(prompt):
        console.print("[yellow]Cleanup cancelled; no files were changed.[/yellow]")
        return

    # Validation and previews must not create lock files. Recheck under the lock
    # so another writer cannot add unreviewed files while the user decides.
    with job_lock(_validate_job_path(job)):
        if _plan(job, artifacts) != plan:
            raise CleanupError("Job changed after the preview. Review cleanup again.")
        if plan.deliverables:
            _final_only_cleanup(job, plan.deliverables)
        else:
            for root in plan.roots:
                shutil.rmtree(root)
            console.print("[green]Artifact cleanup complete.[/green]")


def _final_only_cleanup(job_path: Path, deliverables: FinalDeliverables) -> None:
    token = uuid.uuid4().hex
    staging = job_path.parent / f".{job_path.name}.final-only-{token}"
    backup = job_path.parent / f".{job_path.name}.cleanup-backup-{token}"
    swapped = False
    try:
        _copy_and_verify(deliverables, staging)
        os.replace(job_path, backup)
        try:
            os.replace(staging, job_path)
            swapped = True
        except OSError as error:
            os.replace(backup, job_path)
            raise CleanupError(
                f"Could not install compact job; original restored: {error}"
            ) from error
        try:
            shutil.rmtree(backup)
        except OSError as error:
            raise CleanupError(
                f"Compact job created, but the recoverable backup remains at {backup}: {error}"
            ) from error
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if not swapped and backup.exists() and not job_path.exists():
            os.replace(backup, job_path)

    console.print("[green]Final-only cleanup complete.[/green]")
    for path in sorted(job_path.iterdir()):
        console.print(f"  {path}", markup=False)
