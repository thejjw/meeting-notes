# Contributing to meeting-notes

Thank you for your interest in contributing!

## Development Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone the repository,
and run these commands from its root:

```powershell
uv sync --locked --group dev
uv run --no-sync pytest tests/unit/ -m "not integration and not slow"
uv run --no-sync ruff check .
uv run --locked --group dev --extra all pyright
```

`--locked` checks that `uv.lock` matches the project without rewriting it.
After an intentional dependency change, run `uv lock` and commit the updated
lockfile with `pyproject.toml`. `--no-sync` uses the environment from the first
command. Strict Pyright checks `src` with optional backend packages installed;
this last command can download large ML libraries. Repeat the first command
to return to the development environment without extras.

## Project Structure

- `src/meeting_notes/` - Main package
  - `cli.py` - Command definitions and option parsing
  - `configure.py` - Interactive and unattended setup, configuration editing
  - `diagnostics.py` - Doctor, readiness checks and resource estimates
  - `management.py` - Runtime and model provisioning, verification and cache commands
  - `pipeline.py` - Job orchestration and processing stages
- `docs/` - [Quickstart](docs/quickstart.md), operating guides and design notes
- `tests/` - Unit and integration tests
- `config/` - Configuration examples
- `src/meeting_notes/presets/` - Bundled profiles
- `docker/` - Docker configurations
- `src/meeting_notes/prompts/` - Bundled summarization prompts
- `src/meeting_notes/schemas/` - Bundled JSON schemas

## Python Version Requirement (`==3.12.*`)

> [!NOTE]
> **Last Audited:** 2026-07-28  
> Re-evaluate this constraint when PyPI publishes stable pre-compiled wheels for Python 3.13+ across `ctranslate2`, `faster-whisper`, `onnxruntime`, and `pyannote.audio`.

The project strictly pins Python to `3.12.x` in `pyproject.toml` (`requires-python = "==3.12.*"`).

### Rationale & Culprit Dependencies:
- **Binary Wheel Availability:** Key ML and inference backends (`ctranslate2` for `faster-whisper`, `onnxruntime`, `pyannote.audio`, and PyTorch/`torchaudio`) distribute native C/C++/CUDA binaries tied to specific CPython ABI tags (`cp312`).
- **Zero-Compiler Setup:** Newer CPython versions (Python 3.13+) currently lack pre-built wheels for dependencies like `ctranslate2`, forcing fallback to building from source (which fails on systems lacking Visual Studio C++ Build Tools or CUDA SDKs).
- **Automatic Toolchain Management:** `uv` automatically downloads and isolates `cpython-3.12.x` inside `.venv`, allowing developers with higher host Python versions (e.g., Python 3.13/3.14) to build and run seamlessly without altering their system Python.

## Adding a New ASR Backend

1. Create `src/meeting_notes/asr/your_backend.py`
2. Implement the `ASRBackend` abstract class
3. Register in `src/meeting_notes/asr/registry.py`
4. Add tests in `tests/unit/`

## Adding a New Summarizer Adapter

1. Create adapter class in `src/meeting_notes/summarization/adapters.py`
2. Implement `SummarizerAdapter` abstract class
3. Register with `register_adapter()`
4. Add tests

## Code Style

- Python 3.12 (strictly `==3.12.*`)
- Type hints on all public functions
- ruff for linting
- pyright for type checking
- Conventional Commits for git messages

## Testing

```powershell
# Unit tests only
uv run --locked --group dev pytest tests/unit/

# All tests including integration
uv run --locked --group dev pytest

# Specific test file
uv run --locked --group dev pytest tests/unit/test_config.py
```

### Manual GitHub Actions checks

CI never starts on a push, pull request, or schedule. Once `ci.yml` is on the
default branch, contributors with write access can select **Actions → CI →
Run workflow**, choose a branch, and click **Run workflow**.

Linux and Windows run unit tests excluding integration and slow tests.
Linux also runs Ruff; Windows runs
strict Pyright with the `all` extra. Each job has a 15-minute limit. Starting
another run for the same ref cancels the previous run.

## Git Workflow

1. Create a feature branch
2. Make changes with conventional commits
3. Run tests and linter
4. Submit a pull request

## Questions?

Open an issue or start a discussion.
