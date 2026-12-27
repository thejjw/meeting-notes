"""Read job checkpoints and retry the selected job rather than allocating a new one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from meeting_notes.config import load_config
from meeting_notes.errors import JobError, MeetingNotesError
from meeting_notes.jobs import load_manifest
from meeting_notes.planning import STAGES

app = typer.Typer(help="List, inspect and retry existing recording jobs.")


def _summary(job: Path) -> dict[str, Any]:
    manifest = load_manifest(job, required=True)
    stages = manifest["stages"]
    states = {name: stages[name].get("status", "unknown") for name in STAGES if name in stages}
    state = next((s for s in states.values() if s != "completed"), "completed" if states else "new")
    return {
        "job_dir": str(job.resolve()),
        "source": manifest["source"].get("original_filename"),
        "status": state,
        "updated_at": manifest.get("updated_at"),
        "stages": states,
    }


@app.command("list")
def list_jobs(
    config_path: Annotated[str | None, typer.Option("--config")] = None,
    output_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List jobs with saved manifests in the configured data directory."""
    try:
        root = Path(load_config(config_path).project.data_dir) / "meetings"
        rows: list[dict[str, Any]] = []
        for path in sorted(root.glob("*/manifest.json")):
            try:
                rows.append(_summary(path.parent))
            except (JobError, OSError) as error:
                rows.append({"job_dir": str(path.parent.resolve()), "status": "unreadable"})
                typer.echo(str(error), err=True)
    except (MeetingNotesError, OSError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    if output_json:
        typer.echo(json.dumps(rows, ensure_ascii=False))
    elif not rows:
        typer.echo(f"No jobs found in {root}.")
    else:
        for row in rows:
            typer.echo(f"{row['status']}\t{row['job_dir']}")


@app.command("status")
def job_status(
    job_dir: Path,
    output_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show recorded stage states without probing providers or modifying the job."""
    try:
        row = _summary(job_dir)
    except (JobError, OSError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    if output_json:
        typer.echo(json.dumps(row, ensure_ascii=False))
        return
    typer.echo(f"Job: {row['job_dir']}\nSource: {row['source']}\nStatus: {row['status']}")
    for stage, status in row["stages"].items():
        typer.echo(f"  {stage}: {status}")


@app.command("retry")
def retry_job(
    job_dir: Path,
    config_path: Annotated[str | None, typer.Option("--config")] = None,
    profile: Annotated[str | None, typer.Option("--profile")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    output_json: Annotated[bool, typer.Option("--json")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    local_only: Annotated[bool, typer.Option("--local-only")] = False,
    copy_to_input: Annotated[bool, typer.Option("--copy-to-input")] = False,
) -> None:
    """Resume this exact job using current settings and verified checkpoints."""
    from meeting_notes.pipeline import run_pipeline

    try:
        job = job_dir.resolve()
        source = load_manifest(job, required=True)["source"]
        original = source.get("original_path")
        name = source.get("original_filename")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise JobError("Missing or invalid recording name. Run 'process FILE' instead.")
        path = Path(original) if isinstance(original, str) else None
        if not path or not path.is_file():
            if copy_to_input:
                raise JobError("Restore the original recording before using --copy-to-input.")
            path = job / "source" / name
        if not path.is_file():
            raise JobError(f"Restore the original recording or its job copy: {path}")
    except (JobError, OSError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    run_pipeline(
        str(path),
        config_path=config_path,
        profile=profile,
        retry_dir=job,
        resume=True,
        dry_run=dry_run,
        output_json=output_json,
        verbose=verbose,
        local_only=local_only,
        copy_to_input=copy_to_input,
    )
