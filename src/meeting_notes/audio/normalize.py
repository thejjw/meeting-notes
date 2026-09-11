"""FFmpeg-based audio normalization for transcription input."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from meeting_notes.subprocess_utils import run_command

if TYPE_CHECKING:
    from pathlib import Path

log = structlog.get_logger()

CHANNEL_STRATEGIES = ("downmix", "left", "right", "auto_snr")


def _probe_channel_count(input_path: Path, ffprobe_path: str) -> int:
    """Return the audio channel count of the input file."""
    result = run_command(
        [
            ffprobe_path,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(input_path),
        ],
        timeout=30.0,
        label="ffprobe-channels",
    )
    try:
        return max(1, int(result.stdout.strip() or "1"))
    except ValueError:
        return 1


def _channel_rms_levels(input_path: Path, ffmpeg_path: str) -> list[float]:
    """Return per-channel RMS level of the first audio stream."""
    result = run_command(
        [
            ffmpeg_path,
            "-v",
            "info",
            "-i",
            str(input_path),
            "-map",
            "0:a:0",
            "-af",
            "astats=metadata=1:reset=0",
            "-f",
            "null",
            "-",
        ],
        timeout=120.0,
        label="ffmpeg-astats",
    )
    levels: list[float] = []
    for line in result.stderr.splitlines():
        if "RMS level dB" in line:
            try:
                levels.append(float(line.rsplit(":", 1)[-1].strip()))
            except ValueError:
                continue
    return levels


def normalize_audio(
    input_path: Path,
    output_path: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    codec: str = "pcm_s16le",
    channel_strategy: str = "downmix",
    highpass_hz: int | None = None,
    lowpass_hz: int | None = None,
    loudnorm_enabled: bool = False,
    loudnorm_lufs: float = -20.0,
    loudnorm_range: float = 11.0,
    loudnorm_peak: float = -2.0,
    extra_filters: list[str] | None = None,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Normalize audio to mono 16kHz PCM WAV using FFmpeg.

    Args:
        input_path: Source audio/video file.
        output_path: Destination WAV file.
        sample_rate: Output sample rate (default 16000).
        channels: Output channels (default 1 = mono).
        codec: Output codec (default pcm_s16le).
        channel_strategy: Channel selection before downmix ("downmix",
            "left", "right", or "auto_snr"). Default preserves history.
        highpass_hz: Optional high-pass filter frequency.
        lowpass_hz: Optional low-pass filter frequency.
        loudnorm_enabled: Enable EBU R128 loudness normalization.
        loudnorm_lufs: Target integrated loudness in LUFS.
        loudnorm_range: Target loudness range.
        loudnorm_peak: Target true peak in dB.
        extra_filters: Additional FFmpeg filter expressions.
        ffmpeg_path: Path to ffmpeg executable.

    Returns:
        Path to the normalized output file.

    Raises:
        RuntimeError: If FFmpeg fails.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if channel_strategy not in CHANNEL_STRATEGIES:
        raise ValueError(
            f"Unknown channel_strategy '{channel_strategy}'. "
            f"Expected one of: {', '.join(CHANNEL_STRATEGIES)}."
        )

    channel_filter: str | None = None
    if channels == 1 and channel_strategy in {"left", "right", "auto_snr"}:
        source_channels = _probe_channel_count(input_path, ffmpeg_path)
        if channel_strategy in {"left", "right"} and source_channels >= 2:
            channel_index = 0 if channel_strategy == "left" else 1
            channel_filter = f"pan=mono|c0=c{channel_index}"
        elif channel_strategy == "auto_snr" and source_channels >= 2:
            levels = _channel_rms_levels(input_path, ffmpeg_path)
            if len(levels) >= 2:
                dominant = max(range(len(levels)), key=lambda i: levels[i])
                runner_up = max(
                    (i for i in range(len(levels)) if i != dominant),
                    key=lambda i: levels[i],
                )
                # Only isolate a channel when it is overwhelmingly louder
                # than the runner-up; balanced multi-speaker captures
                # (table recorders, calls) must keep the full downmix.
                if levels[dominant] - levels[runner_up] >= 10.0:
                    channel_filter = f"pan=mono|c0=c{dominant}"
                    log.info(
                        "audio.channel_selected",
                        channel=dominant,
                        rms_levels=levels,
                    )
                else:
                    log.info("audio.channel_downmix_kept", rms_levels=levels)

    # Build filter chain
    filters: list[str] = []

    if highpass_hz:
        filters.append(f"highpass=f={highpass_hz}")
    if lowpass_hz:
        filters.append(f"lowpass=f={lowpass_hz}")
    if extra_filters:
        filters.extend(extra_filters)

    if loudnorm_enabled:
        filters.append(f"loudnorm=I={loudnorm_lufs}:LRA={loudnorm_range}:TP={loudnorm_peak}")

    # Build FFmpeg command
    args = [
        ffmpeg_path,
        "-y",  # Overwrite output
        "-i",
        str(input_path),
        "-vn",  # No video
        "-acodec",
        codec,
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
    ]

    if channel_filter:
        filters.insert(0, channel_filter)

    if filters:
        args.extend(["-af", ",".join(filters)])

    args.append(str(output_path))

    log.info(
        "audio.normalize",
        input=str(input_path),
        output=str(output_path),
        sample_rate=sample_rate,
        channels=channels,
        channel_strategy=channel_strategy,
        filters=filters if filters else None,
    )

    result = run_command(args, timeout=300.0, label="ffmpeg-normalize")
    if not result.success:
        raise RuntimeError(
            f"FFmpeg normalization failed (exit {result.returncode}):\n"
            f"  stderr: {result.stderr[:500]}"
        )

    log.info(
        "audio.normalized",
        output=str(output_path),
        output_size=output_path.stat().st_size if output_path.exists() else 0,
    )

    return output_path


def create_normalized_path(job_dir: Path, original_filename: str) -> Path:
    """Create the standard normalized audio path within a job directory.

    Args:
        job_dir: Job directory path.
        original_filename: Original source filename (for reference).

    Returns:
        Path to audio/normalized.wav within the job directory.
    """
    return job_dir / "audio" / "normalized.wav"
