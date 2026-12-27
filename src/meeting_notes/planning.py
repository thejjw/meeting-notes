"""Read-only processing plan shared by previews and real runs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from meeting_notes.errors import JobError
from meeting_notes.jobs import compute_stage_fingerprint, file_sha256, stage_is_stale

if TYPE_CHECKING:
    from meeting_notes.config import MeetingNotesConfig

STAGES = ("prepare", "transcribe", "diarize", "merge", "summarize", "render", "finalize")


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
        local = summary.backend == "lemonade"
        inputs["summarize"] = {
            "options": summary.model_dump(),
            "prompt": _file_identity(
                summary.lemonade.prompt_path if local else summary.prompt_path
            ),
            "schema": None if local else _file_identity(summary.output_schema_path),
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


def _outputs_exist(job: Path, stage: str, manifest: dict[str, Any]) -> bool:
    if stage == "finalize":
        publication = manifest.get("finalized", {})
        paths: list[str] = publication.get("managed_paths", [])
        return (
            bool(paths)
            and all(Path(p).is_file() for p in paths)
            and all(Path(p).is_file() for p in publication.get("external_paths", []))
        )
    if stage == "summarize":
        provider = manifest["stages"][stage].get("provider", {})
        name = "summary.md" if provider.get("output_format") == "markdown" else "summary.json"
        artifact = job / "summary" / name
    else:
        artifact = (
            job
            / {
                "prepare": "audio/normalized.wav",
                "transcribe": "asr/transcript.raw.json",
                "diarize": "diarization/diarization.json",
                "merge": "transcript/transcript.merged.json",
                "render": "output/minutes.md",
            }[stage]
        )
    return artifact.is_file() and artifact.stat().st_size > 0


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
) -> dict[str, str]:
    """Return the ordered suffix to run, paired with chained input fingerprints."""
    inputs = _inputs(config, job, source, copy_to_input)
    if from_stage is not None and force_stage is not None:
        raise JobError("Use either --from or --force-stage, not both.")
    for flag, name in (("--from", from_stage), ("--force-stage", force_stage)):
        if name is not None and name not in inputs:
            raise JobError(
                f"Invalid or disabled {flag} stage '{name}'. Choose: {', '.join(inputs)}"
            )

    pending: dict[str, str] = {}
    fingerprint = source_hash
    for stage, settings in inputs.items():
        fingerprint = compute_stage_fingerprint(fingerprint, {stage: settings})
        if not pending and stage not in (from_stage, force_stage):
            previous = manifest.get("stages", {}).get(stage, {})
            current = not stage_is_stale(manifest, stage, fingerprint)
            # Explicit restarts can use completed jobs predating stage fingerprints.
            legacy = from_stage and not previous.get("config_fingerprint")
            if (current or (legacy and previous.get("status") == "completed")) and _outputs_exist(
                job, stage, manifest
            ):
                continue
            if from_stage:
                raise JobError(f"Cannot start at {from_stage}: rerun from {stage} first.")
        pending[stage] = fingerprint
    return pending
