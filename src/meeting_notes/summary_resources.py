"""Resolve packaged summary assets and prepare the configured provider."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from meeting_notes.config import SummarizationConfig
    from meeting_notes.summarization.adapters import SummarizerAdapter, SummaryResult


class ProviderUnavailable(RuntimeError):
    """The configured provider is unavailable or disallowed by local-only mode."""


def _resource(raw: str, default: str, label: str) -> Path:
    path = Path(raw).expanduser()
    # Historical defaults are package resources, never files in an untrusted cwd.
    if path == Path(default):
        path = Path(__file__).parent / default
    if not path.is_file():
        raise FileNotFoundError(f"Summarization {label} file not found: {path}")
    return path


def summary_paths(options: SummarizationConfig) -> tuple[Path, Path | None]:
    """Return the effective prompt and optional structured output schema."""
    if options.backend == "lemonade":
        prompt = _resource(
            options.lemonade.prompt_path, "prompts/meeting-summary-local.md", "prompt"
        )
        return prompt, None
    prompt = _resource(options.prompt_path, "prompts/meeting-summary.md", "prompt")
    schema = None
    if options.output_schema_path:
        schema = _resource(
            options.output_schema_path, "schemas/meeting-summary.schema.json", "schema"
        )
    return prompt, schema


@dataclass(frozen=True)
class SummaryProvider:
    adapter: SummarizerAdapter
    prompt_path: Path
    schema_path: Path | None
    timeout_seconds: int
    language: str

    def summarize(
        self,
        transcript: str,
        *,
        speaker_resolution: str,
        extra_context: str = "",
        probe: bool = False,
    ) -> SummaryResult:
        """Send a transcript with the selected prompt, schema and review context."""
        prompt = self.prompt_path.read_text(encoding="utf-8")
        if extra_context:
            prompt = f"{extra_context}\n\n{prompt}"
        metadata: dict[str, object] = {
            "language": self.language,
            "speaker_resolution": speaker_resolution,
        }
        if probe:
            metadata["probe"] = True
        return self.adapter.summarize(
            transcript,
            prompt=prompt,
            schema_path=self.schema_path,
            timeout_seconds=self.timeout_seconds,
            metadata=metadata,
        )


def summary_provider(options: SummarizationConfig, *, local_only: bool) -> SummaryProvider:
    """Validate assets and provider availability without sending a transcript."""
    from meeting_notes.summarization.adapters import configured_adapter_options, get_adapter

    backend = options.backend
    if local_only and backend in {"codex", "codex_cli", "opencode", "mimo", "claude"}:
        raise ProviderUnavailable(
            f"Summarization adapter '{backend}' is not allowed with --local-only."
        )
    prompt, schema = summary_paths(options)
    adapter = get_adapter(backend, **configured_adapter_options(options))
    if not adapter.is_available():
        detail = (
            f"Start Lemonade Server manually at {options.lemonade.base_url}."
            if backend == "lemonade"
            else "Check command and PATH."
        )
        raise ProviderUnavailable(f"Summarization adapter '{backend}' is not available. {detail}")
    timeout = (
        options.lemonade.request_timeout_seconds
        if backend == "lemonade"
        else options.timeout_seconds
    )
    return SummaryProvider(adapter, prompt, schema, timeout, options.language)
