# Configure meeting-notes

[Quickstart](quickstart.md) · [Command reference](commands.md)

## Choose a setup method

Run **one** of these alternatives from the repository root. The interactive
wizard lets you select a device, language, speaker identification and summary
provider. For a guided first run, see the [quickstart](quickstart.md).

```bash
# First run — interactive wizard
uv run meeting-notes configure

# Config only — safe CPU defaults
uv run meeting-notes configure --accept-defaults

# Alternatively, create config plus verified runtime and model in one step
uv run meeting-notes configure --accept-defaults --provision --yes

# Edit config manually
# Windows: %APPDATA%\meeting-notes\config.yaml
# Linux:   ~/.config/meeting-notes/config.yaml
```

`configure --accept-defaults` alone only writes configuration. Add `--provision` to
install assets. Large models require `--yes` in non-interactive use.
If a configuration already exists, `--accept-defaults` stops before downloading.
Only add `--overwrite` to back up the file and replace it with CPU defaults.
`--yes` approves downloads, not configuration replacement.

CPU defaults enable Codex and speaker diarization. Run `codex login` and
complete [diarization setup](diarization.md), or disable unwanted stages
with `uv run meeting-notes config edit`.

## Find the active configuration

Commands that load settings check `--config`, then `MEETING_NOTES_CONFIG`,
then `meeting-notes.yaml` in the current directory, then the [user config](storage.md#per-user-application-data).
The wizard writes to the user config unless given `--config`. Use the same
explicit path for setup and processing if you keep several profiles.

```powershell
uv run meeting-notes config status
uv run meeting-notes config show --resolved
```

## One-run profiles

```powershell
uv run meeting-notes process "$recording" --profile safe-cpu --dry-run
uv run meeting-notes process "$recording" --profile .\english.yaml --no-finalize-names
```

Use a [bundled profile](../src/meeting_notes/presets) or a `.yaml` or `.yml`
file. A profile overlays the active configuration without changing it on
disk. For example, `english.yaml` can contain only `asr: {language: en}`.
Explicit CLI options take precedence over the profile. Unknown settings
are rejected. Switching engines or models can clear incompatible executable
or model paths; provision the required assets before processing.

## Example settings

This excerpt shows a CPU configuration without speaker identification, not
all the defaults. Edit the corresponding keys in a generated file. See the
[complete example](../config/meeting-notes.example.yaml) for other options.

```yaml
runtime:
  device: cpu                    # cpu baseline; npu/vulkan for Lemonade Whisper
  asr_backend: whisper_cpp       # also lemonade, qwen3_asr_lemonade, faster_whisper

asr:
  model: large-v3-turbo          # tiny, base, small, medium, large-v3, large-v3-turbo
  language: ko                   # ko, en, auto

diarization:
  enabled: false                 # requires pyannote and a model when enabled

summarization:
  enabled: true
  backend: codex                 # codex, opencode, mimo, claude, local_command, lemonade
  codex:
    model: gpt-6-luna            # null inherits the Codex CLI default
    reasoning_effort: null       # null inherits the Codex CLI default
  claude:
    model: sonnet                # floating alias; null inherits Claude settings
    effort: null                 # null inherits the Claude Code default
```

## Language configuration

`asr.language` is shared by every transcription backend. Each backend receives
one dominant-language hint for each transcription chunk; there is no supported
two-language value such as `ko,en` or `[ko, en]`. For the Korean/English
technical meetings this project primarily targets:

```yaml
asr:
  language: ko
```

Use `ko` when the conversation is Korean-dominant but includes English product
names, technical terms, or ordinary code-switching. Both multilingual Whisper
and Qwen can still emit English text; `ko` does not mean that every recognized
token must be Korean. Use `en` for English-dominant dialogue.

Use `auto` when the dominant language is genuinely unknown:

```yaml
asr:
  language: auto
```

`auto` is not sentence- or speaker-level bilingual detection. The active engine
detects one dominant language independently for each ASR chunk. It is useful
when the language is unknown or when substantial Korean-heavy and English-heavy
sections fall into different chunks. It is usually not better for an ordinary
Korean meeting containing English terminology, and rapid sentence-by-sentence
switching remains a model limitation. In that common case, select the dominant
language explicitly (`ko` or `en`). Qwen also passes the one detected language
to its forced aligner, so mixed-language timestamps can be imperfect even when
the transcript contains both languages.

The managed `tiny`, `base`, `small`, `medium`, `large-v3`, and
`large-v3-turbo` files are multilingual models rather than English-only `.en`
variants. Other supported examples include `zh` (Chinese), `ja` (Japanese),
`de` (German), `fr` (French), `es` (Spanish), `pt` (Portuguese), and `vi`
(Vietnamese). See OpenAI's
[authoritative language-code list](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py)
for the complete set. Other languages are available on a best-effort basis;
project maintenance and fixtures primarily exercise Korean, English, and
mixed Korean/English technical dialogue, and Whisper quality varies by
language.

## Whisper model choice

`large-v3-turbo` is the recommended default for transcription. OpenAI describes
it as substantially faster than the large model with minimal accuracy loss,
while its whisper.cpp disk and memory footprint is approximately the same as
`medium`. OpenAI's evaluation also shows that multilingual recognition
generally improves as model size increases:
[Whisper README](https://github.com/openai/whisper/blob/main/README.md) and
[Whisper paper](https://cdn.openai.com/papers/whisper.pdf).

- Use `large-v3-turbo` for the normal Korean/English transcription workflow.
- Use `small` when download size or available memory is constrained, accepting
  a larger multilingual accuracy tradeoff.
- Use `large-v3` when quality matters more than memory and runtime.
- Use `medium` or `large-v3` for `task: translate`. Turbo is optimized for
  transcription and does not translate non-English speech into English.
