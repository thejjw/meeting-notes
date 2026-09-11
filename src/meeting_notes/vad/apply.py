"""Apply Voice Activity Detection results to the transcription pipeline.

VAD is optional and must never break a transcription run: when the backend
is unavailable or detection fails, every entry point fails open (returns
the input unchanged).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from meeting_notes.asr.base import ASRSegment
    from meeting_notes.config import MeetingNotesConfig
    from meeting_notes.vad.base import VADBackend, VADSegment

log = structlog.get_logger()

#: Config values that select pipeline-level VAD. "backend_native" means the
#: ASR backend handles voice detection itself; the pipeline does nothing.
PIPELINE_VAD_BACKENDS = frozenset({"none", "backend_native", "silero"})


def resolve_vad_backend(config: MeetingNotesConfig) -> VADBackend | None:
    """Build the configured pipeline VAD backend, or None when not applicable."""
    backend_name = config.vad.backend
    if backend_name not in PIPELINE_VAD_BACKENDS:
        raise ValueError(
            f"Unknown vad.backend '{backend_name}'. "
            f"Expected one of: {', '.join(sorted(PIPELINE_VAD_BACKENDS))}."
        )
    if not config.vad.enabled or backend_name != "silero":
        return None

    from meeting_notes.vad.silero import SileroVADBackend

    backend = SileroVADBackend(model_path=config.vad.model_path)
    if not backend.is_available():
        log.warning(
            "vad.unavailable",
            backend="silero",
            detail="onnxruntime is not installed; install it to enable VAD filtering.",
        )
        return None
    return backend


def detect_speech_regions(
    audio_path: Path,
    backend: VADBackend | None,
    config: MeetingNotesConfig,
) -> list[VADSegment] | None:
    """Detect speech regions in the normalized audio.

    Returns None when VAD produced no data (backend unavailable or
    detection failed) so callers can fail open. A successful run always
    returns a list, possibly empty: empty means the recording contains no
    speech detectable at the configured threshold.
    """
    if backend is None:
        return None
    try:
        regions = backend.detect(
            audio_path,
            threshold=config.vad.threshold,
            min_speech_ms=config.vad.min_speech_ms,
            min_silence_ms=config.vad.min_silence_ms,
            speech_pad_ms=config.vad.speech_pad_ms,
        )
    except Exception as error:  # VAD must not fail transcription
        log.warning("vad.detect_failed", error=str(error))
        return None
    log.info("vad.speech_regions", regions=len(regions))
    return regions


def speech_silence_midpoints(
    regions: Sequence[VADSegment] | None,
    *,
    total_duration: float,
    minimum_gap_seconds: float = 1.0,
) -> list[float]:
    """Return midpoints of non-speech gaps long enough to split audio on."""
    if not regions:
        return []
    midpoints: list[float] = []
    cursor = 0.0
    for region in regions:
        gap = region.start - cursor
        if gap >= minimum_gap_seconds:
            midpoints.append(round((cursor + region.start) / 2, 3))
        cursor = max(cursor, region.end)
    if total_duration - cursor >= minimum_gap_seconds:
        midpoints.append(round((cursor + total_duration) / 2, 3))
    return midpoints


def cull_asr_segments(
    segments: Sequence[ASRSegment],
    speech_regions: Sequence[VADSegment] | None,
    *,
    minimum_coverage: float = 0.5,
) -> list[ASRSegment]:
    """Drop ASR segments that fall mostly outside detected speech regions.

    Hallucinated text (subtitle loops, ghost phrases) is produced from
    non-speech audio; those segments overlap the speech mask very little.

    speech_regions=None means VAD produced no data and the input is
    returned unchanged (fail open). An empty list means VAD ran and found
    no speech anywhere, so every ASR segment is a hallucination and all
    are dropped.
    """
    if speech_regions is None or not segments:
        return list(segments)
    if not speech_regions:
        log.warning("vad.no_speech_detected_culling_all", culled=len(segments))
        return []

    kept: list[ASRSegment] = []
    for segment in segments:
        duration = segment.end - segment.start
        if duration <= 0:
            kept.append(segment)
            continue
        covered = 0.0
        for region in speech_regions:
            overlap_start = max(segment.start, region.start)
            overlap_end = min(segment.end, region.end)
            if overlap_end > overlap_start:
                covered += overlap_end - overlap_start
        coverage = covered / duration
        if coverage >= minimum_coverage:
            kept.append(segment)
        else:
            log.info(
                "vad.segment_culled",
                segment_id=segment.id,
                start=segment.start,
                end=segment.end,
                coverage=round(coverage, 3),
                text=segment.text[:40],
            )
    return kept
