"""Read-only processing plan shared by previews and real runs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from meeting_notes.errors import JobError
from meeting_notes.jobs import compute_stage_fingerprint, file_sha256
from meeting_notes.summary_resources import summary_paths

if TYPE_CHECKING:
    from meeting_notes.config import MeetingNotesConfig

STAGES = ("prepare", "transcribe", "diarize", "merge", "summarize", "render", "finalize")


class StageSelectionError(JobError):
    """An invalid command-line combination rather than a processing failure."""


def _file_identity(path: str | Path | None, *, large: bool = False) -> str:
    if not path or not (file := Path(path)).is_file():
        return ""
    if large:
        # Avoid reading gigabytes of model weights just to preview a run.
        stat = file.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"
    return file_sha256(file)


def _inputs(
    config: MeetingNotesConfig, job: Path, source: Path, copy_to_input: bool
) -> dict[str, object]:
    runtime = config.runtime
    inputs: dict[str, object] = {
        "prepare": {
            "filename": source.name,
            "audio": config.audio.model_dump(exclude={"chunking"}),
            "ffmpeg": runtime.ffmpeg_path,
            "ffprobe": runtime.ffprobe_path,
        },
        "transcribe": {
            "runtime": runtime.model_dump(),
            "asr": config.asr.model_dump(),
            "model": _file_identity(config.asr.model_path, large=True),
            "vad": config.vad.model_dump(),
            "vad_model": _file_identity(config.vad.model_path, large=True),
            "chunking": config.audio.chunking.model_dump(),
        },
    }
    diarization = config.diarization
    if diarization.enabled:
        inputs["diarize"] = diarization.model_dump(exclude={"speaker_map_path"})
    glossary = config.glossary
    inputs["merge"] = {
        "glossary": glossary.model_dump(),
        "global": _file_identity(glossary.path) if glossary.enabled else None,
        "job": _file_identity(job / "glossary.yaml") if glossary.enabled else None,
        "speaker_map": _file_identity(diarization.speaker_map_path)
        if diarization.enabled
        else None,
    }
    summary = config.summarization
    if summary.enabled:
        prompt, schema = summary_paths(summary)
        inputs["summarize"] = {
            "options": summary.model_dump(),
            "prompt": _file_identity(prompt),
            "schema": _file_identity(schema) if schema else None,
        }
        inputs["render"] = config.render.model_dump()
        if config.naming.enabled and config.naming.finalize_after_summary:
            inputs["finalize"] = {
                "naming": config.naming.model_dump(),
                "copy_to_input": copy_to_input,
                "destination": str(source.resolve().parent) if copy_to_input else None,
                "copy_source": config.project.copy_source_into_job,
                "mtime": source.stat().st_mtime_ns,
            }
    return inputs


def _outputs(job: Path, stage: str, manifest: dict[str, Any]) -> list[Path]:
    if stage == "finalize":
        publication = manifest.get("finalized", {})
        managed: list[str] = publication.get("managed_paths", [])
        external: list[str] = publication.get("external_paths", [])
        return [Path(p) for p in managed + external] if managed else []
    if stage == "transcribe":
        names: list[str] = manifest["stages"][stage].get("outputs", ["transcript.raw.json"])
        return [job / "asr" / name for name in names]
    if stage in {"summarize", "render"}:
        provider = manifest["stages"].get("summarize", {}).get("provider", {})
        markdown = provider.get("output_format") == "markdown"
        if stage == "summarize":
            return [job / "summary" / ("summary.md" if markdown else "summary.json")]
        paths = [job / "output/minutes.md"]
        if not markdown:
            paths.append(job / "output/summary.json")
        return paths
    return [
        job
        / {
            "prepare": "audio/normalized.wav",
            "diarize": "diarization/diarization.json",
            "merge": "transcript/transcript.merged.json",
        }[stage]
    ]


def checkpoint_outputs(job: Path, stage: str, manifest: dict[str, Any]) -> None:
    """Bind the completed stage to its actual artifacts, including published copies."""
    paths = _outputs(job, stage, manifest)
    if not paths:
        raise JobError(f"No outputs for {stage}.")
    manifest["stages"][stage]["output_sha256"] = [file_sha256(path) for path in paths]


def refresh_review_outputs(
    job: Path, manifest: dict[str, Any], *, transcript_changed: bool = False
) -> None:
    """Keep deliberate review edits distinct from damaged pipeline artifacts."""
    for stage in ("merge", "summarize", "render"):
        if stage == "merge" and not transcript_changed:
            continue
        record = manifest.get("stages", {}).get(stage, {})
        if record.get("status") == "completed" and record.get("output_sha256"):
            checkpoint_outputs(job, stage, manifest)


def _stale_reason(
    job: Path, stage: str, manifest: dict[str, Any], fingerprint: str, *, trust_legacy: bool
) -> str | None:
    previous = manifest.get("stages", {}).get(stage, {})
    if not previous:
        return "not run yet"
    if previous.get("status") != "completed":
        return f"previous status: {previous.get('status', 'unknown')}"
    saved = previous.get("config_fingerprint")
    if saved and saved != fingerprint:
        return "inputs or settings changed"
    paths = _outputs(job, stage, manifest)
    if not paths:
        return "missing outputs"
    digests: list[str] = previous.get("output_sha256", [])
    if digests and len(paths) != len(digests):
        return "output list changed"
    for index, path in enumerate(paths):
        if not path.is_file():
            return f"missing output: {path.name}"
        if digests and file_sha256(path) != digests[index]:
            return f"checksum mismatch: {path.name}"
        if not digests and not path.stat().st_size:
            return f"empty output: {path.name}"
    if not trust_legacy and (not saved or not digests):
        return "no verified checkpoint"
    return None


def plan_stages(
    config: MeetingNotesConfig,
    job: Path,
    source: Path,
    source_hash: str,
    manifest: dict[str, Any],
    *,
    from_stage: str | None,
    force_stage: str | None,
    copy_to_input: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return pending fingerprints and an explanation for each enabled stage."""
    inputs = _inputs(config, job, source, copy_to_input)
    if from_stage is not None and force_stage is not None:
        raise StageSelectionError("Use either --from or --force-stage, not both.")
    for flag, name in (("--from", from_stage), ("--force-stage", force_stage)):
        if name is not None and name not in inputs:
            raise StageSelectionError(
                f"Invalid or disabled {flag} stage '{name}'. Choose: {', '.join(inputs)}"
            )

    pending: dict[str, str] = {}
    reasons: dict[str, str] = {}
    fingerprint = source_hash
    for stage, settings in inputs.items():
        fingerprint = compute_stage_fingerprint(fingerprint, {stage: settings})
        if stage == from_stage:
            reason = "requested by --from"
        elif stage == force_stage:
            reason = "requested by --force-stage"
        elif pending:
            reason = f"rerunning after {next(iter(pending))}"
        else:
            reason = _stale_reason(
                job, stage, manifest, fingerprint, trust_legacy=from_stage is not None
            )
            if reason is None:
                previous = manifest["stages"][stage]
                reasons[stage] = (
                    "inputs and checksums match"
                    if previous.get("output_sha256") and previous.get("config_fingerprint")
                    else "legacy outputs trusted by --from"
                )
                continue
            if from_stage:
                raise JobError(
                    f"Cannot start at {from_stage}: rerun from {stage} first ({reason})."
                )
        pending[stage] = fingerprint
        reasons[stage] = reason
    return pending, reasons
