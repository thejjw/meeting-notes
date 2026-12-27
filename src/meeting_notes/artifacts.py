"""Pinned, verified external artifacts used by meeting-notes."""

from __future__ import annotations

from typing import TypedDict

WHISPER_CPP_VERSION = "v1.9.6"
WHISPER_CPP_BINARY_TAG = "b5907"
WHISPER_CPP_REVISION = "96ec4d9823e9d0211944172da35f9f29134af990"
WHISPER_CPP_REPOSITORY = "https://github.com/ggml-org/whisper.cpp.git"

CPU_ARCHIVES: dict[tuple[str, str], tuple[str, str]] = {
    ("windows", "x86_64"): (
        "whisper-bin-x64.zip",
        "ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b",
    ),
    ("windows", "x86"): (
        "whisper-bin-Win32.zip",
        "6758a64559eaf8a83e74b50040a234fb9a690c6e97190c1576216c90bbd8f7ec",
    ),
    ("windows", "arm64"): (
        "whisper-bin-win-cpu-arm64.zip",
        "4e522946827dcbc517d3cd7ee8d6cfe760e8143076924ac8513622694aa3ccfd",
    ),
    ("linux", "x86_64"): (
        "whisper-bin-ubuntu-x64.tar.gz",
        "a6199027fe5b4239c84171d2bca4c0ff44ec86a515494d5a39b237b212d429bd",
    ),
    ("linux", "arm64"): (
        "whisper-bin-ubuntu-arm64.tar.gz",
        "da2e86ac058e1db0281167355428665b82c0d92e4506d186a3894bec55ceefef",
    ),
}

CUDA_ARCHIVES: dict[tuple[str, str], tuple[str, str]] = {
    ("windows", "x86_64"): (
        "whisper-bin-win-cuda-12.4.0-x64.zip",
        "34f872ce724ca1ff0a4afca481853e5ee74250f8cb22153e499f953562846039",
    ),
}


class ModelArtifact(TypedDict):
    sha256: str
    size: int


# SHA-256 values are the official LFS/Xet object digests published by
# https://huggingface.co/ggerganov/whisper.cpp.
MODEL_ARTIFACTS: dict[str, ModelArtifact] = {
    "tiny": {
        "sha256": "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
        "size": 77_713_815,
    },
    "base": {
        "sha256": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
        "size": 147_964_211,
    },
    "small": {
        "sha256": "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
        "size": 487_601_967,
    },
    "medium": {
        "sha256": "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
        "size": 1_533_763_059,
    },
    "large-v3": {
        "sha256": "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
        "size": 3_095_033_483,
    },
    "large-v3-turbo": {
        "sha256": "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
        "size": 1_624_555_275,
    },
}


def model_url(name: str) -> str:
    """Return the official GGML model download URL."""
    return f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"
