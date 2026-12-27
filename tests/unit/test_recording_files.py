"""Recording integrity and safe export behavior."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from meeting_notes.errors import JobError
from meeting_notes.recording_files import (
    copy_recording,
    export_generation,
    recording_needs_copy,
    verify_recording,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO


_AUDIO = b"original audio"
_HASH = hashlib.sha256(_AUDIO).hexdigest()[:16]


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if sys.platform != "win32" or not target.is_dir():
            pytest.skip(f"Symlinks unavailable: {exc}")
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
        )


def test_missing_and_same_size_corrupt_recordings(tmp_path: Path) -> None:
    source = tmp_path / "meeting.wav"
    source.write_bytes(_AUDIO)
    stored = tmp_path / "job" / "source" / source.name
    assert recording_needs_copy(source, stored, _HASH)
    assert not stored.parent.exists()
    with pytest.raises(JobError):
        verify_recording(stored, _HASH)

    stored.parent.mkdir(parents=True)
    stored.write_bytes(_AUDIO[::-1])
    assert recording_needs_copy(source, stored, _HASH)
    assert stored.read_bytes() == _AUDIO[::-1]
    with pytest.raises(JobError):
        verify_recording(stored, _HASH)
    copy_recording(source, stored, _HASH)
    assert stored.read_bytes() == _AUDIO
    assert not recording_needs_copy(source, stored, _HASH)
    verify_recording(stored, _HASH)


def test_stale_source_hash_preserves_previous_recording(tmp_path: Path) -> None:
    source = tmp_path / "meeting.wav"
    source.write_bytes(_AUDIO[::-1])
    stored = tmp_path / "job" / "source" / source.name
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"previous")
    with pytest.raises(JobError, match="hash"):
        copy_recording(source, stored, _HASH)
    assert stored.read_bytes() == b"previous"
    assert list(stored.parent.iterdir()) == [stored]


def test_source_changes_after_last_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "meeting.wav"
    source.write_bytes(_AUDIO)
    stored = tmp_path / "job" / "source" / source.name
    copy = shutil.copyfileobj

    def mutate(stream: BinaryIO, output: BinaryIO, length: int) -> None:
        copy(stream, output, length)
        source.write_bytes(b"new")

    monkeypatch.setattr(shutil, "copyfileobj", mutate)
    with pytest.raises(JobError, match="changed"):
        copy_recording(source, stored, _HASH)
    assert not list(stored.parent.iterdir())


@pytest.mark.parametrize("directory", [False, True])
def test_recording_refuses_redirected_storage(tmp_path: Path, directory: bool) -> None:
    source = tmp_path / "meeting.wav"
    source.write_bytes(_AUDIO)
    stored = tmp_path / "job" / "source" / source.name
    stored.parent.parent.mkdir()
    if directory:
        _link(stored.parent, tmp_path)
    else:
        stored.parent.mkdir()
        _link(stored, source)
    with pytest.raises(JobError):
        recording_needs_copy(source, stored, _HASH)
    with pytest.raises(JobError):
        copy_recording(source, stored, _HASH)
    with pytest.raises(JobError):
        verify_recording(stored, _HASH)
    assert source.read_bytes() == _AUDIO


def test_export_returns_numbered_paths_and_preserves_tree(tmp_path: Path) -> None:
    generation = tmp_path / "publication"
    (generation / "json").mkdir(parents=True)
    (generation / "json" / "summary.json").write_bytes(b"{}")
    (generation / "meeting.wav").write_bytes(_AUDIO)
    (tmp_path / "meeting.wav").write_bytes(b"input")
    (tmp_path / "meeting_02.wav").write_bytes(b"prior export")
    exported = export_generation(generation, tmp_path)
    summary = tmp_path / "json" / "summary.json"
    recording = tmp_path / "meeting_03.wav"
    assert set(exported) == {str(summary), str(recording)}
    assert recording.read_bytes() == _AUDIO
    assert summary.read_bytes() == b"{}"
    assert (tmp_path / "meeting.wav").read_bytes() == b"input"
    assert (tmp_path / "meeting_02.wav").read_bytes() == b"prior export"


def test_export_skips_live_and_dangling_links(tmp_path: Path) -> None:
    generation = tmp_path / "publication"
    generation.mkdir()
    (generation / "notes.md").write_bytes(b"notes")
    original = tmp_path / "original"
    original.write_bytes(b"untouched")
    _link(tmp_path / "notes.md", original)
    _link(tmp_path / "notes_02.md", tmp_path / "missing")
    result = tmp_path / "notes_03.md"
    assert export_generation(generation, tmp_path) == [str(result)]
    assert result.read_bytes() == b"notes"
    assert original.read_bytes() == b"untouched"
    assert not (tmp_path / "missing").exists()


def test_export_rejects_nested_directory_escape(tmp_path: Path) -> None:
    generation = tmp_path / "publication"
    (generation / "run" / "details").mkdir(parents=True)
    (generation / "run" / "details" / "report.md").write_bytes(b"report")
    destination = tmp_path / "input"
    (destination / "run").mkdir(parents=True)
    _link(destination / "run" / "details", tmp_path)
    with pytest.raises(JobError):
        export_generation(generation, destination)
    assert not (tmp_path / "report.md").exists()
    link = destination / "run" / "details"
    assert link.is_symlink() or link.is_junction()


def test_export_rolls_back_partial_and_completed_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generation = tmp_path / "publication"
    (generation / "run").mkdir(parents=True)
    (generation / "minutes.md").write_bytes(b"new")
    (generation / "run" / "report.md").write_bytes(b"report")
    original = tmp_path / "minutes.md"
    original.write_bytes(b"old")

    def fail_report(stream: BinaryIO, output: BinaryIO, length: int) -> None:
        data = stream.read(length)
        if data == b"report":
            output.write(data[:1])
            raise OSError("disk full")
        output.write(data)

    monkeypatch.setattr(shutil, "copyfileobj", fail_report)
    with pytest.raises(OSError, match="disk full"):
        export_generation(generation, tmp_path)
    assert set(tmp_path.iterdir()) == {generation, original}
    assert original.read_bytes() == b"old"
    assert (generation / "run" / "report.md").read_bytes() == b"report"
