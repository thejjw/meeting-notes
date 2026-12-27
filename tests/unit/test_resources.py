"""Tests for resource catalog and system probes."""

from __future__ import annotations

from unittest.mock import patch

from meeting_notes import resources
from meeting_notes.resources import (
    WHISPER_CPP_RESOURCES,
    CPUDetection,
    MemoryDetection,
    SystemDiagnostics,
    check_model_fit,
    detect_system,
    format_diagnostics_table,
    get_resource_estimate,
)


class TestResourceCatalog:
    """Test resource catalog parsing and lookup."""

    def test_whisper_cpp_resources_populated(self) -> None:
        assert len(WHISPER_CPP_RESOURCES) >= 5
        for name in ["tiny", "base", "small", "medium", "large-v3"]:
            assert name in WHISPER_CPP_RESOURCES

    def test_resource_estimate_fields(self) -> None:
        est = WHISPER_CPP_RESOURCES["medium"]
        assert est.model_name == "medium"
        assert est.backend == "whisper_cpp"
        assert est.disk_size_mib > 0
        assert est.reference_memory_mb > 0
        assert est.recommended_free_ram_gb > 0
        assert est.confidence in ("official_reference", "estimated", "measured_local")

    def test_get_resource_estimate(self) -> None:
        est = get_resource_estimate("medium", "whisper_cpp")
        assert est is not None
        assert est.model_name == "medium"

    def test_get_resource_estimate_unknown(self) -> None:
        est = get_resource_estimate("nonexistent", "whisper_cpp")
        assert est is None


class TestModelFit:
    """Test model fit checking against detected system."""

    def test_fit_with_sufficient_ram(self) -> None:
        diag = SystemDiagnostics()
        diag.memory = MemoryDetection(total_ram_gb=128.0, available_ram_gb=100.0)

        est = get_resource_estimate("tiny", "whisper_cpp")
        assert est is not None
        status, _reason = check_model_fit(est, diag)
        assert status == "available"

    def test_fit_with_insufficient_ram(self) -> None:
        diag = SystemDiagnostics()
        diag.memory = MemoryDetection(total_ram_gb=2.0, available_ram_gb=1.0)

        est = get_resource_estimate("large-v3", "whisper_cpp")
        assert est is not None
        status, _reason = check_model_fit(est, diag)
        assert status in ("not_detected", "available_with_warning")


class TestSystemDetection:
    """Exercise diagnostic aggregation without inspecting the host."""

    def test_cuda_takes_priority_over_vulkan(self) -> None:
        with (
            patch.object(resources, "platform") as platform,
            patch.object(resources, "_detect_wsl", return_value=False),
            patch.object(resources, "_detect_cpu", return_value=CPUDetection()),
            patch.object(resources, "_detect_memory", return_value=MemoryDetection()),
            patch.object(resources, "_detect_vulkan", return_value=[{"name": "Integrated"}]),
            patch.object(resources, "_detect_rocm", return_value=[]),
            patch.object(
                resources, "_detect_cuda", return_value=(True, "Discrete, 8192 MiB, 4096 MiB, 550")
            ),
            patch.object(resources, "_detect_tool_version", return_value=(False, "")),
        ):
            platform.system.return_value = "Linux"
            diag = detect_system()

        assert diag.platform_label == "linux"
        assert diag.gpu.backend == "cuda"
        assert diag.gpu.device_name == "Discrete"
        assert diag.gpu.vram_gb == 8
        assert diag.gpu.free_vram_gb == 4
        assert not diag.tools.whisper_cpp_available

    def test_format_diagnostics_table(self) -> None:
        table = format_diagnostics_table(SystemDiagnostics(os_name="Linux"))
        assert "Detected system" in table
        assert "OS:" in table
        assert "CPU:" in table
        assert "System RAM:" in table
