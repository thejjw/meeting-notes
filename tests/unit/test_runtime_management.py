"""Tests for managed runtime/model safety and whisper.cpp device flags."""

from __future__ import annotations

import hashlib
import json
import tarfile
import zipfile
from io import BytesIO
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import typer

from meeting_notes.asr.registry import _resolve_whisper_threads
from meeting_notes.asr.whisper_cpp import WhisperCppBackend
from meeting_notes.config import MeetingNotesConfig, SetupConfig, load_config, save_config
from meeting_notes.diagnostics import _latest_transcript_metadata, diarization_recommendations
from meeting_notes.diarization.pyannote import PyannoteDiarizationBackend
from meeting_notes.diarization.setup import (
    resolve_hf_token,
    run_diarization_setup,
)
from meeting_notes.errors import DiarizationUnavailableError
from meeting_notes.pipeline import (
    _apply_speaker_overrides,
    _asr_remediation,
    _print_dry_run,
    _print_pipeline_timing,
    _run_diarize,
    _run_merge,
)
from meeting_notes.resources import _detect_vulkan
from meeting_notes.runtime import (
    RuntimeInstallError,
    build_commands,
    install_cuda,
    safe_extract,
    select_cpu_asset,
    select_cuda_asset,
    validate_cuda_executable,
    verify_checksum,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_select_windows_x64_verified_asset() -> None:
    asset = select_cpu_asset(system="Windows", machine="AMD64")
    assert asset.filename == "whisper-bin-x64.zip"
    assert "/releases/download/b5907/whisper-bin-x64.zip" in asset.url
    assert len(asset.sha256) == 64


def test_select_windows_arm64_verified_asset() -> None:
    asset = select_cpu_asset(system="Windows", machine="ARM64")
    assert asset.filename == "whisper-bin-win-cpu-arm64.zip"
    assert "/releases/download/b5907/whisper-bin-win-cpu-arm64.zip" in asset.url
    assert len(asset.sha256) == 64


def test_select_linux_arm64_asset() -> None:
    asset = select_cpu_asset(system="Linux", machine="aarch64")
    assert asset.filename == "whisper-bin-ubuntu-arm64.tar.gz"


def test_select_cuda_asset_windows_x64() -> None:
    asset = select_cuda_asset(system="Windows", machine="AMD64")
    assert asset.filename == "whisper-bin-win-cuda-12.4.0-x64.zip"
    assert asset.sha256 == "34f872ce724ca1ff0a4afca481853e5ee74250f8cb22153e499f953562846039"
    assert "/releases/download/b5907/whisper-bin-win-cuda-12.4.0-x64.zip" in asset.url
    assert asset.platform == "windows"
    assert asset.architecture == "x86_64"


def test_select_cuda_asset_unsupported_platform() -> None:
    with pytest.raises(RuntimeInstallError, match="No upstream prebuilt CUDA archive"):
        select_cuda_asset(system="Linux", machine="x86_64")


def test_select_cuda_asset_unsupported_version() -> None:
    with pytest.raises(RuntimeInstallError, match="No verified CUDA archive metadata"):
        select_cuda_asset(version="v99.9.9", system="Windows", machine="AMD64")


def test_validate_cuda_executable_success(tmp_path: Path) -> None:
    exe = tmp_path / "whisper-cli.exe"
    exe.write_text("binary", encoding="utf-8")
    with patch(
        "meeting_notes.runtime.subprocess.run",
        return_value=type(
            "Proc",
            (),
            {
                "returncode": 0,
                "stdout": "usage: whisper-cli.exe\n",
                "stderr": (
                    "ggml_cuda_init: found 1 CUDA devices\n"
                    "load_backend: loaded CUDA backend from ggml-cuda.dll\n"
                ),
            },
        ),
    ):
        validate_cuda_executable(exe)


def test_validate_cuda_executable_rejects_missing_backend(tmp_path: Path) -> None:
    exe = tmp_path / "whisper-cli.exe"
    exe.write_text("binary", encoding="utf-8")
    with (
        patch(
            "meeting_notes.runtime.subprocess.run",
            return_value=type(
                "Proc",
                (),
                {
                    "returncode": 0,
                    "stdout": "usage: whisper-cli.exe\n",
                    "stderr": "load_backend: loaded CPU backend\n",
                },
            ),
        ),
        pytest.raises(RuntimeInstallError, match="did not detect an active CUDA device"),
    ):
        validate_cuda_executable(exe)

def test_validate_cuda_executable_rejects_zero_cuda_devices(tmp_path: Path) -> None:
    exe = tmp_path / "whisper-cli.exe"
    exe.write_text("binary", encoding="utf-8")
    with (
        patch(
            "meeting_notes.runtime.subprocess.run",
            return_value=type(
                "Proc",
                (),
                {
                    "returncode": 0,
                    "stdout": "usage: whisper-cli.exe\n",
                    "stderr": (
                        "ggml_cuda_init: found 0 CUDA devices\n"
                        "load_backend: loaded CUDA backend from ggml-cuda.dll\n"
                    ),
                },
            ),
        ),
        pytest.raises(RuntimeInstallError, match="did not detect an active CUDA device"),
    ):
        validate_cuda_executable(exe)


def test_install_cuda_mocked(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"

    def fake_download(_url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("Release/whisper-cli.exe", "fake-cuda-binary")
            z.writestr("Release/ggml-cuda.dll", "fake-cuda-dll")

    with (
        patch("meeting_notes.runtime.download_file", side_effect=fake_download) as mock_dl,
        patch("meeting_notes.runtime.verify_checksum"),
        patch("meeting_notes.runtime.validate_cuda_executable"),
        patch("meeting_notes.runtime.normalize_platform", return_value="windows"),
        patch("meeting_notes.runtime.normalize_architecture", return_value="x86_64"),
    ):
        installed = install_cuda(cache_dir=cache_dir)
        assert installed.is_file()
        assert installed.name == "whisper-cli.exe"
        manifest_path = installed.parent.parent / "manifest.json"
        assert manifest_path.is_file()
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest_data["backend"] == "cuda"
        assert mock_dl.call_count == 1

        # Second install should reuse cached manifest and not download again
        reinstalled = install_cuda(cache_dir=cache_dir)
        assert reinstalled == installed
        assert mock_dl.call_count == 1

def test_provision_runtime_dispatches_cuda(tmp_path: Path) -> None:
    from meeting_notes.management import install_whisper_runtime

    config = MeetingNotesConfig()
    config.runtime.device = "cuda"
    fake_exe = tmp_path / "whisper-cli.exe"
    fake_exe.write_text("binary", encoding="utf-8")

    with patch("meeting_notes.runtime.install_cuda", return_value=fake_exe) as mock_install:
        result = install_whisper_runtime(config)
        assert result == fake_exe
        assert config.runtime.whisper_cpp_path == str(fake_exe.resolve())
        mock_install.assert_called_once()


def test_provision_runtime_rejects_unsupported_device() -> None:
    from meeting_notes.management import install_whisper_runtime

    config = MeetingNotesConfig()
    config.runtime.device = "unknown-device"

    with pytest.raises(RuntimeError, match=r"Managed whisper\.cpp supports cpu, vulkan, or cuda"):
        install_whisper_runtime(config)

def test_checksum_verification(tmp_path: Path) -> None:
    artifact = tmp_path / "asset"
    artifact.write_bytes(b"verified")
    verify_checksum(artifact, hashlib.sha256(b"verified").hexdigest())
    with pytest.raises(RuntimeInstallError, match="Checksum mismatch"):
        verify_checksum(artifact, "0" * 64)


def test_safe_zip_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escape.txt", "bad")
    with pytest.raises(RuntimeInstallError, match="Unsafe archive"):
        safe_extract(archive, tmp_path / "out")


def test_safe_tar_rejects_symlink(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as output:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "target"
        output.addfile(info, BytesIO())
    with pytest.raises(RuntimeInstallError, match="link is not allowed"):
        safe_extract(archive, tmp_path / "out")


def test_vulkan_build_commands_are_pinned(tmp_path: Path) -> None:
    commands = build_commands(tmp_path / "source", tmp_path / "build", tmp_path / "install")
    assert "--branch" in commands[0]
    assert "v1.9.6" in commands[0]
    assert "-DGGML_VULKAN=1" in commands[1]


def test_whisper_cpu_is_strictly_no_gpu(tmp_path: Path) -> None:
    args = WhisperCppBackend()._build_args(
        audio_path=tmp_path / "audio.wav",
        model_path=tmp_path / "model.bin",
        language="ko",
        task="transcribe",
        initial_prompt=None,
        word_timestamps=False,
        threads=4,
        extra_args=["--print-progress"],
        device="cpu",
        model_variant="fp16",
        flash_attention=False,
        gpu_device=None,
    )
    assert "--no-gpu" in args
    assert "--no-flash-attn" in args
    assert "--device" not in args
    assert args[-1] == "--print-progress"


def test_whisper_vulkan_selects_configured_gpu(tmp_path: Path) -> None:
    args = WhisperCppBackend()._build_args(
        audio_path=tmp_path / "audio.wav",
        model_path=tmp_path / "model.bin",
        language="ko",
        task="transcribe",
        initial_prompt=None,
        word_timestamps=False,
        threads=0,
        extra_args=None,
        device="vulkan",
        model_variant="fp16",
        flash_attention=True,
        gpu_device="2",
    )
    index = args.index("--device")
    assert args[index + 1] == "2"
    assert "--flash-attn" in args
    assert "--no-gpu" not in args


def test_whisper_parses_v1_9_json_offsets() -> None:
    payload = json.dumps(
        {
            "transcription": [
                {
                    "offsets": {"from": 1500, "to": 3250},
                    "text": " hello ",
                }
            ]
        }
    )
    segments = WhisperCppBackend()._parse_output(payload)
    assert len(segments) == 1
    assert segments[0].start == 1.5
    assert segments[0].end == 3.25
    assert segments[0].text == "hello"


def test_whisper_repairs_invalid_utf8_model_output(tmp_path: Path) -> None:
    output = tmp_path / "transcription.json"
    output.write_bytes(
        b'{"transcription":[{"text":"bad ' + bytes([0xEB]) + b' text"}]}'
    )

    decoded, replacements, first_offset = WhisperCppBackend._read_json_output(output)

    assert replacements == 1
    assert first_offset == 31
    assert "\ufffd" in decoded
    parsed = WhisperCppBackend()._parse_output(decoded, fallback_to_text=False)
    assert parsed[0].text == "bad \ufffd text"


def test_whisper_invalid_json_does_not_silently_become_empty_transcript() -> None:
    with pytest.raises(RuntimeError, match="invalid JSON"):
        WhisperCppBackend()._parse_output('{"transcription": [', fallback_to_text=False)


def test_whisper_auto_threads_respect_configured_cap() -> None:
    config = MeetingNotesConfig()
    config.runtime.threads = 0
    config.runtime.max_auto_threads = 8
    config.runtime.reserve_logical_cores = 2

    with patch("meeting_notes.asr.registry.os.cpu_count", return_value=32):
        assert _resolve_whisper_threads(config) == 8

    config.runtime.threads = 12
    assert _resolve_whisper_threads(config) == 12


def test_vulkan_summary_parser_is_case_insensitive() -> None:
    summary = """
    GPU0:
        deviceName = AMD Radeon(TM) 8060S Graphics
        deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    """
    with patch("meeting_notes.resources._run_command", return_value=(True, summary)):
        devices = _detect_vulkan()
    assert devices == [
        {
            "name": "AMD Radeon(TM) 8060S Graphics",
            "type": "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU",
        }
    ]


def test_remediation_lists_exact_runtime_model_and_doctor_commands(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config = MeetingNotesConfig(
        setup=SetupConfig(completed=True),
        runtime={"device": "vulkan", "whisper_cpp_path": "whisper-cli"},
        asr={"model": "large-v3", "model_path": None},
    )
    runtimes = [
        {
            "backend": "cpu",
            "healthy": True,
            "executable_path": str(tmp_path / "whisper-cli.exe"),
        }
    ]
    with (
        patch("meeting_notes.runtime.installed_runtimes", return_value=runtimes),
        patch(
            "meeting_notes.runtime.vulkan_prerequisites",
            return_value=["cmake", "C++ compiler"],
        ),
    ):
        message = _asr_remediation(config, str(config_path))

    assert "runtime install --device vulkan" in message
    assert "runtime install --device cpu" in message
    assert "models download large-v3" in message
    assert "doctor --config" in message
    assert str(config_path.resolve()) in message


def test_diarization_recommendations_are_actionable() -> None:
    config = MeetingNotesConfig()
    config.diarization.enabled = True
    guidance = diarization_recommendations(
        config,
        {"pyannote_installed": False, "hf_token_ready": False},
    )
    message = "\n".join(guidance)
    assert "uv sync --extra diarization" in message
    assert "meeting-notes diarization setup" in message
    assert "cannot accept them on your behalf" in message
    assert "--from diarize" in message


def test_local_diarization_model_does_not_recommend_hf_token(tmp_path: Path) -> None:
    config = MeetingNotesConfig()
    config.diarization.enabled = True
    config.diarization.model_path = str(tmp_path / "local-pipeline")
    guidance = diarization_recommendations(
        config,
        {
            "pyannote_installed": True,
            "hf_token_ready": False,
            "local_diarization_model_ready": True,
        },
    )
    assert guidance == []


def test_hf_environment_token_takes_precedence() -> None:
    with patch.dict("os.environ", {"TEST_HF_TOKEN": "secret"}, clear=False):
        token, source = resolve_hf_token("TEST_HF_TOKEN")
    assert token == "secret"
    assert source == "environment variable TEST_HF_TOKEN"


def test_diarization_setup_reuses_managed_local_snapshot(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config = MeetingNotesConfig(setup=SetupConfig(completed=True))
    save_config(config, config_path)
    destination = tmp_path / "managed-model"
    destination.mkdir()
    (destination / "config.yaml").write_text("pipeline: test", encoding="utf-8")

    with (
        patch(
            "meeting_notes.diarization.setup.managed_diarization_dir",
            return_value=destination,
        ),
        patch("meeting_notes.diarization.setup.version", return_value="4.0.7"),
    ):
        run_diarization_setup(config_path=str(config_path))

    updated = load_config(str(config_path))
    assert updated.diarization.enabled is True
    assert updated.diarization.model_path == str(destination.resolve())


def test_enabled_unavailable_diarization_fails_instead_of_silently_skipping(
    tmp_path: Path,
) -> None:
    normalized = tmp_path / "audio" / "normalized.wav"
    normalized.parent.mkdir(parents=True)
    normalized.write_bytes(b"wave")
    config = MeetingNotesConfig()
    config.diarization.enabled = True
    manifest = {"stages": {}}

    with (
        patch(
            "meeting_notes.diarization.pyannote.PyannoteDiarizationBackend.is_available",
            return_value=False,
        ),
        patch("meeting_notes.pipeline._module_available", return_value=False),
        patch("meeting_notes.diarization.setup.resolve_hf_token", return_value=(None, None)),
        pytest.raises(DiarizationUnavailableError),
    ):
        _run_diarize(tmp_path, manifest, config)

    assert manifest["stages"]["diarize"]["status"] == "failed"
    assert manifest["stages"]["diarize"]["runtime"]["min_speakers"] == 2
    assert manifest["stages"]["diarize"]["runtime"]["max_speakers"] is None


def test_process_speaker_overrides_are_invocation_only() -> None:
    config = MeetingNotesConfig(diarization={"num_speakers": 3, "max_speakers": 8})

    overridden = _apply_speaker_overrides(
        config,
        num_speakers=None,
        min_speakers=4,
        max_speakers=10,
    )

    assert overridden.diarization.num_speakers is None
    assert overridden.diarization.min_speakers == 4
    assert overridden.diarization.max_speakers == 10
    assert config.diarization.num_speakers == 3
    assert config.diarization.max_speakers == 8


def test_exact_speaker_override_cannot_be_combined_with_range() -> None:
    with pytest.raises(typer.BadParameter, match="cannot be combined"):
        _apply_speaker_overrides(
            MeetingNotesConfig(),
            num_speakers=4,
            min_speakers=None,
            max_speakers=10,
        )


def test_dry_run_reports_unbounded_speaker_policy(tmp_path: Path) -> None:
    with patch("meeting_notes.pipeline.console") as console:
        _print_dry_run(
            MeetingNotesConfig(),
            tmp_path / "meeting.wav",
            tmp_path / "job",
            ["prepare", "diarize"],
        )

    rendered = "\n".join(str(call.args[0]) for call in console.print.call_args_list if call.args)
    assert "Speaker policy: automatic (min=2, max=unbounded)" in rendered


def test_pipeline_timing_reports_elapsed_audio_and_speed() -> None:
    manifest = {"source": {"duration_seconds": 3130.0}}

    with patch("meeting_notes.pipeline.console") as console:
        _print_pipeline_timing("complete", 872.0, manifest)

    rendered = "\n".join(str(call.args[0]) for call in console.print.call_args_list if call.args)
    assert "Elapsed: 14m 32s" in rendered
    assert "Audio: 52m 10s (3.6x real-time speed)" in rendered


def test_pipeline_timing_omits_audio_when_duration_is_unavailable() -> None:
    with patch("meeting_notes.pipeline.console") as console:
        _print_pipeline_timing("failed", 12.0, {"source": {}})

    rendered = "\n".join(str(call.args[0]) for call in console.print.call_args_list if call.args)
    assert "Elapsed before failed: 12s" in rendered
    assert "Audio:" not in rendered


def test_merge_reconstructs_diarization_turns_and_assigns_speakers(
    tmp_path: Path,
) -> None:
    raw_path = tmp_path / "asr" / "transcript.raw.json"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text(
        json.dumps(
            {
                "metadata": {"backend": "whisper_cpp"},
                "segments": [
                    {
                        "id": "segment-000001",
                        "start": 0.0,
                        "end": 4.0,
                        "text": "hello",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    diarization_path = tmp_path / "diarization" / "diarization.json"
    diarization_path.parent.mkdir(parents=True)
    diarization_path.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "turn_id": "turn-000001",
                        "start": 0.0,
                        "end": 4.0,
                        "speaker": "SPEAKER_00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest: dict = {"stages": {}}
    config = MeetingNotesConfig(glossary={"enabled": False})

    _run_merge(tmp_path, manifest, config)

    merged = json.loads(
        (tmp_path / "transcript" / "transcript.merged.json").read_text(encoding="utf-8")
    )
    assert merged["segments"][0]["speaker"] == "SPEAKER_00"
    assert manifest["stages"]["merge"]["status"] == "completed"


def test_latest_transcript_metadata_reports_actual_backend(tmp_path: Path) -> None:
    transcript = tmp_path / "meetings" / "job" / "asr" / "transcript.raw.json"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        json.dumps(
            {
                "metadata": {
                    "backend": "whisper_cpp",
                    "model": "large-v3-turbo",
                    "device": "cpu",
                    "language": "ko",
                }
            }
        ),
        encoding="utf-8",
    )
    config = MeetingNotesConfig(project={"data_dir": str(tmp_path)})
    metadata = _latest_transcript_metadata(config)
    assert metadata is not None
    assert metadata["backend"] == "whisper_cpp"
    assert metadata["device"] == "cpu"


def test_pyannote_uses_exclusive_diarization_when_available(tmp_path: Path) -> None:
    class Turn:
        start = 1.0
        end = 2.5

    class Output:
        def __init__(self) -> None:
            self.exclusive_speaker_diarization = [(Turn(), "SPEAKER_00")]
            self.speaker_diarization = [(Turn(), "WRONG")]

    received: dict[str, object] = {}

    def fake_pipeline(audio: object, **kwargs: object) -> Output:
        assert isinstance(audio, dict)
        received.update(audio)
        received["params"] = kwargs
        return Output()

    backend = PyannoteDiarizationBackend(use_exclusive=True)
    backend._pipeline = fake_pipeline
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wave")
    with patch.object(
        backend,
        "_read_pcm_wave",
        return_value={"waveform": object(), "sample_rate": 16000},
    ):
        result = backend.diarize(audio)
    assert result.turns[0].speaker == "SPEAKER_00"
    assert received["sample_rate"] == 16000
    assert received["params"] == {"min_speakers": 2}


def test_pyannote_forwards_explicit_speaker_counts(tmp_path: Path) -> None:
    class Turn:
        def __init__(self, index: int) -> None:
            self.start = float(index)
            self.end = float(index + 1)

    class Output:
        def __init__(self) -> None:
            self.exclusive_speaker_diarization = [
                (Turn(index), f"SPEAKER_{index:02d}") for index in range(10)
            ]
            self.speaker_diarization: list[object] = []

    calls: list[dict[str, object]] = []

    def fake_pipeline(_audio: object, **kwargs: object) -> Output:
        calls.append(kwargs)
        return Output()

    backend = PyannoteDiarizationBackend(use_exclusive=True)
    backend._pipeline = fake_pipeline
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wave")
    with patch.object(
        backend,
        "_read_pcm_wave",
        return_value={"waveform": object(), "sample_rate": 16000},
    ):
        result = backend.diarize(audio, min_speakers=2, max_speakers=12)
        backend.diarize(audio, num_speakers=10, min_speakers=2, max_speakers=12)

    assert calls == [
        {"min_speakers": 2, "max_speakers": 12},
        {"num_speakers": 10},
    ]
    assert len(result.speakers) == 10


def test_pyannote_rocm_uses_managed_worker(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.yaml").write_text("pipeline: fixture", encoding="utf-8")
    runtime = tmp_path / "runtime"
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wave")
    payload = {
        "turns": [
            {
                "turn_id": "turn-000000",
                "start": 0.0,
                "end": 1.0,
                "speaker": "SPEAKER_00",
                "source": str(model),
            }
        ],
        "speakers": ["SPEAKER_00"],
        "model": str(model),
    }
    completed = type(
        "Completed",
        (),
        {"returncode": 0, "stdout": json.dumps(payload), "stderr": ""},
    )()
    backend = PyannoteDiarizationBackend(
        model_path=model,
        device="rocm-hybrid",
        rocm_gpu_runtime_path=runtime,
    )
    with (
        patch("meeting_notes.diarization.pyannote.validate_runtime"),
        patch("meeting_notes.diarization.pyannote.subprocess.run", return_value=completed) as run,
    ):
        result = backend.diarize(audio, min_speakers=2, max_speakers=10)
    request = json.loads(run.call_args.kwargs["input"])
    assert request["max_speakers"] == 10
    assert result.device == "rocm-hybrid"
    assert result.speakers == ["SPEAKER_00"]
