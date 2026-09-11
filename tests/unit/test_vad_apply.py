"""Tests for pipeline VAD application (culling and silence alignment)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from meeting_notes.asr.base import ASRSegment
from meeting_notes.config import MeetingNotesConfig
from meeting_notes.vad.apply import (
    PIPELINE_VAD_BACKENDS,
    cull_asr_segments,
    resolve_vad_backend,
    speech_silence_midpoints,
)
from meeting_notes.vad.base import VADSegment
from meeting_notes.vad.none import NoVADBackend


def _segment(start: float, end: float, text: str = "word") -> ASRSegment:
    return ASRSegment(id=f"seg-{start}", start=start, end=end, text=text)


    def test_none_regions_fail_open(self) -> None:
        segments = [_segment(0.0, 5.0, "ghost subtitle loop")]
        assert cull_asr_segments(segments, None, minimum_coverage=0.5) == segments

    def test_empty_regions_cull_everything(self) -> None:
        """VAD ran and found no speech: every ASR segment is hallucinated."""
        segments = [
            _segment(0.0, 5.0, "ghost subtitle loop"),
            _segment(30.0, 40.0, "credit hallucination"),
        ]
        assert cull_asr_segments(segments, [], minimum_coverage=0.5) == []

    def test_segment_inside_speech_is_kept(self) -> None:
        regions = [VADSegment(start=0.0, end=10.0)]
        segments = [_segment(1.0, 3.0, "real speech")]
        assert cull_asr_segments(segments, regions) == segments

    def test_ghost_segment_outside_speech_is_culled(self) -> None:
        regions = [VADSegment(start=0.0, end=5.0)]
        segments = [
            _segment(0.5, 2.5, "real speech"),
            _segment(6.0, 12.0, "subtitle credit hallucination"),
        ]
        kept = cull_asr_segments(segments, regions, minimum_coverage=0.5)
        assert [segment.text for segment in kept] == ["real speech"]

    def test_minimum_coverage_threshold(self) -> None:
        regions = [VADSegment(start=0.0, end=4.0)]
        # 50% overlap: kept at 0.5, culled at 0.6.
        segments = [_segment(2.0, 6.0)]
        assert cull_asr_segments(segments, regions, minimum_coverage=0.5) == segments
        assert cull_asr_segments(segments, regions, minimum_coverage=0.6) == []

    def test_zero_coverage_threshold_keeps_everything(self) -> None:
        regions = [VADSegment(start=0.0, end=1.0)]
        segments = [_segment(50.0, 60.0, "anywhere")]
        assert cull_asr_segments(segments, regions, minimum_coverage=0.0) == segments


class TestSpeechSilenceMidpoints:
    """Test silence midpoint derivation for chunk boundary snapping."""

    def test_no_regions_returns_empty(self) -> None:
        assert speech_silence_midpoints([], total_duration=100.0) == []

    def test_interior_and_trailing_gaps(self) -> None:
        regions = [
            VADSegment(start=10.0, end=20.0),
            VADSegment(start=30.0, end=40.0),
        ]
        midpoints = speech_silence_midpoints(regions, total_duration=50.0)
        assert midpoints == [5.0, 25.0, 45.0]

    def test_short_gaps_are_skipped(self) -> None:
        regions = [VADSegment(start=0.2, end=99.8)]
        midpoints = speech_silence_midpoints(
            regions, total_duration=100.0, minimum_gap_seconds=1.0
        )
        assert midpoints == []


class TestResolveVADBackend:
    """Test backend resolution and validation."""

    def test_unknown_backend_rejected_at_config_load(self) -> None:
        with pytest.raises(ValidationError, match=r"vad\.backend"):
            MeetingNotesConfig(vad={"enabled": True, "backend": "whisper"})

    def test_backend_native_is_pipeline_noop(self) -> None:
        config = MeetingNotesConfig(vad={"enabled": True, "backend": "backend_native"})
        assert resolve_vad_backend(config) is None

    def test_disabled_vad_is_pipeline_noop(self) -> None:
        config = MeetingNotesConfig(vad={"enabled": False, "backend": "silero"})
        assert resolve_vad_backend(config) is None

    def test_silero_without_onnxruntime_fails_open(self) -> None:
        config = MeetingNotesConfig(vad={"enabled": True, "backend": "silero"})
        backend = resolve_vad_backend(config)
        # Either onnxruntime is installed (real backend) or the resolver
        # fails open with None; it must never raise.
        assert backend is None or backend.name == "silero"

    def test_no_vad_backend_is_available_everywhere(self) -> None:
        assert NoVADBackend().is_available() is True

        assert sorted(PIPELINE_VAD_BACKENDS) == ["backend_native", "none", "silero"]
