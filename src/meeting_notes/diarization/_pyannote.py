"""Lazy pyannote boundary shared with the standalone ROCm worker."""

from __future__ import annotations

import warnings
from importlib import import_module
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Iterator


class SpeakerPipeline(Protocol):
    def to(self, device: object, /) -> object: ...
    def __call__(self, audio: dict[str, object], /, **params: int) -> object: ...


class _PipelineFactory(Protocol):
    def from_pretrained(
        self, source: str, /, *, token: str | None = None
    ) -> SpeakerPipeline | None: ...


def load_pipeline(source: str, *, token: str | None = None) -> SpeakerPipeline:
    with warnings.catch_warnings():
        # Both runtimes supply decoded waveform tensors instead of using TorchCodec.
        warnings.filterwarnings(
            "ignore",
            message=r"(?s)\s*torchcodec is not installed correctly.*",
            category=UserWarning,
            module=r"pyannote\.audio\.core\.io",
        )
        factory: _PipelineFactory = import_module("pyannote.audio").Pipeline
    if token is None:
        pipeline = factory.from_pretrained(source)
    else:
        pipeline = factory.from_pretrained(source, token=token)
    if pipeline is None:
        raise RuntimeError(f"Could not load pyannote diarization pipeline: {source}")
    return pipeline


class _Turn(Protocol):
    start: float
    end: float


@runtime_checkable
class _Annotation(Protocol):
    def itertracks(self, *, yield_label: bool) -> Iterator[tuple[_Turn, object, str]]: ...


@runtime_checkable
class _TrackPairs(Protocol):
    def __iter__(self) -> Iterator[tuple[_Turn, str]]: ...


def iter_tracks(output: object, use_exclusive: bool) -> Iterator[tuple[_Turn, str]]:
    """Accept wrapped pipeline results, bare annotations, and iterable turn pairs."""
    annotation: object = getattr(output, "exclusive_speaker_diarization", None)
    if not use_exclusive or annotation is None:
        annotation = getattr(output, "speaker_diarization", None)
    if annotation is None:
        annotation = output
    if isinstance(annotation, _Annotation):
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            yield turn, speaker
    elif isinstance(annotation, _TrackPairs):
        yield from annotation
    else:
        raise TypeError("Unsupported pyannote diarization output.")
