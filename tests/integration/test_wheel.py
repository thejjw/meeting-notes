"""Check package resources in a real installation, not an editable checkout."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
def test_installed_wheel(tmp_path: Path) -> None:
    """Build and install the wheel, reusing only the test environment's dependencies."""
    root = Path(__file__).resolve().parents[2]
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(tmp_path)], cwd=root, check=True)
    (wheel,) = tmp_path.glob("meeting_notes-*.whl")
    subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--target", "installed", str(wheel)],
        cwd=tmp_path,
        check=True,
    )
    # Isolate imports from the working directory, PYTHONPATH and user site packages.
    script = """
import json
import sys
from pathlib import Path

installed = Path('installed').resolve()
sys.path.insert(0, str(installed))
from meeting_notes import cli
from meeting_notes.config import MeetingNotesConfig
from meeting_notes.profiles import apply_profile
from meeting_notes.summary_resources import summary_paths

assert Path(cli.__file__).is_relative_to(installed)
config = apply_profile(MeetingNotesConfig(), 'safe-cpu')
assert config.runtime.device == 'cpu'
prompt, schema = summary_paths(config.summarization)
assert prompt.is_relative_to(installed) and prompt.read_text(encoding='utf-8').strip()
assert schema.is_relative_to(installed)
assert 'short_title' in json.loads(schema.read_text(encoding='utf-8'))['properties']
config.summarization.backend = 'lemonade'
local, schema = summary_paths(config.summarization)
assert schema is None and local != prompt and local.read_text(encoding='utf-8').strip()
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)
