"""meeting-notes: Local-first Korean/English meeting transcription and notes."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("meeting-notes")
except PackageNotFoundError:
    # Isolated inference workers import the source tree without installing the package.
    import tomllib
    from pathlib import Path

    with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as manifest:
        __version__ = tomllib.load(manifest)["project"]["version"]
