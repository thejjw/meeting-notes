"""Summary assets must work outside a source checkout."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from meeting_notes.config import SummarizationConfig
from meeting_notes.summary_resources import summary_paths

if TYPE_CHECKING:
    from pathlib import Path


def test_bundled_defaults_ignore_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/meeting-summary.md").write_text("untrusted", encoding="utf-8")
    prompt, schema = summary_paths(SummarizationConfig())
    assert "timestamped meeting transcript" in prompt.read_text(encoding="utf-8")
    assert schema is not None
    assert "title" in json.loads(schema.read_text(encoding="utf-8"))["properties"]

    options = SummarizationConfig(backend="lemonade", output_schema_path="unused.json")
    local_prompt, schema = summary_paths(options)
    assert "Markdown" in local_prompt.read_text(encoding="utf-8")
    assert schema is None


def test_overrides_and_disabled_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    prompt = tmp_path / "custom.md"
    schema = tmp_path / "custom.json"
    options = SummarizationConfig(prompt_path=prompt.name, output_schema_path=str(schema))
    with pytest.raises(FileNotFoundError, match=r"prompt.*custom\.md"):
        summary_paths(options)
    prompt.write_text("Custom instructions", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=r"schema.*custom\.json"):
        summary_paths(options)
    schema.write_text("{}", encoding="utf-8")
    selected, selected_schema = summary_paths(options)
    assert selected.samefile(prompt)
    assert selected_schema == schema
    options.output_schema_path = ""
    assert summary_paths(options) == (selected, None)

    options.backend = "lemonade"
    options.lemonade.prompt_path = str(tmp_path / "missing.md")
    with pytest.raises(FileNotFoundError, match=r"prompt.*missing\.md"):
        summary_paths(options)
    options.lemonade.prompt_path = str(prompt)
    assert summary_paths(options) == (prompt, None)
