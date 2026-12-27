# Summarization backends

[Quickstart](quickstart.md) · [Command reference](commands.md)

Choose the provider under `summarization.backend`. Provider CLIs can send
transcripts off the machine. For local summaries use a local Lemonade URL and
review the [privacy boundaries](architecture.md#3-summarization). Test the
selected provider with `uv run meeting-notes summarizers test` before using
real meeting data. The test sends a sample prompt and can incur usage charges.

| Backend | Config | Notes |
|---------|--------|-------|
| `codex` | `backend: codex` | OpenAI Codex CLI |
| `opencode` | `backend: opencode` | OpenCode CLI |
| `mimo` | `backend: mimo` | Mimo Code CLI |
| `claude` | `backend: claude` | Claude Code CLI |
| `local_command` | `backend: local_command` | Any custom CLI |
| `lemonade` | `backend: lemonade` | Opt-in local best-effort Markdown |

Set `summarization.enabled: false` to skip summarization (transcript-only mode).

## Prompts and schemas

The default `./prompts/` and `./schemas/` filenames refer to bundled files,
not files in the current directory. To customize them, set `prompt_path`
or `output_schema_path` to a distinct path, preferably absolute. For Lemonade
use `lemonade.prompt_path`; Markdown summaries do not use a JSON schema.
A missing custom file stops processing rather than silently changing the
prompt or skipping validation.

## AMD Lemonade local summarization

The setup wizard offers Lemonade summarization independently from the ASR
backend. It defaults to `http://127.0.0.1:13305` and
`Gemma-4-26B-A4B-it-MTP-GGUF`. Start Lemonade Server manually; when it is
reachable, provisioning may download and load the selected model after the
normal large-download confirmation.

```yaml
summarization:
  enabled: true
  backend: lemonade
  lemonade:
    base_url: http://127.0.0.1:13305
    model_id: Gemma-4-26B-A4B-it-MTP-GGUF
    prompt_path: ./prompts/meeting-summary-local.md
    request_timeout_seconds: 7200
    max_completion_tokens: null
```

Lemonade uses its own concise prompt and returns relaxed Markdown rather than
the production JSON schema. It does not request segment quotations or evidence
IDs. Every local summary is marked **Local AI — best-effort summary** because
local generation may be slower and less correct than Codex or another
production-grade summarizer. Clarification regeneration and speaker-driven
summary republishing require structured JSON and are unavailable for this
output format.

With `max_completion_tokens: null`, meeting-notes omits `max_tokens` and lets
the model stop naturally. The model's total context window still includes the
prompt, transcript, reasoning, and visible answer. Set a positive integer only
when an explicit operational cap is wanted; the request timeout remains the
runaway-generation safeguard.

## Codex and Claude model selection

`meeting-notes` passes configured models through each provider's native
`--model` option. A null value omits that option and lets the provider CLI,
user settings, and built-in defaults choose.

For routine transcript summarization, the recommended economical presets are:

```yaml
summarization:
  backend: codex
  codex:
    model: gpt-6-luna
    reasoning_effort: null
```

or:

```yaml
summarization:
  backend: claude
  claude:
    model: sonnet
    effort: null
```

Use `gpt-6.2-sol`, `gpt-6.3-astra`, or `opus` for quality-first runs. Claude's `sonnet` and
`opus` names are provider-supported floating aliases. Codex model names should
use documented full IDs such as `gpt-6-luna`; bare `luna` is not a
documented Codex alias. Set Codex `reasoning_effort` explicitly when stable
behavior matters, or leave it null to inherit the provider default.
When Codex or Claude is selected, the interactive configuration wizard offers
provider default, low, medium, high, and a custom reasoning-effort value.

The `claude` backend sends the transcript through stdin and requests JSON with
`claude -p --output-format json --permission-mode dontAsk`. It does not pass
`--bare`. Your normal Claude login, tool permissions, hooks, and MCP servers
can still apply. Review those settings before sending sensitive transcripts.

## Custom summarization agents

Claude-compatible PowerShell functions can be used without enabling an
implicit shell for every command. For example, an artificial `claude-alt`
function can configure a custom Claude Code endpoint:

```powershell
function claude-alt {
    $savedUrl = $env:ANTHROPIC_BASE_URL
    $savedToken = $env:ANTHROPIC_AUTH_TOKEN
    $savedModel = $env:ANTHROPIC_DEFAULT_SONNET_MODEL
    try {
        $env:ANTHROPIC_BASE_URL = "https://example.invalid/anthropic"
        $env:ANTHROPIC_AUTH_TOKEN = Get-MySecret "CLAUDE_ALT_TOKEN"
        $env:ANTHROPIC_DEFAULT_SONNET_MODEL = "custom-balanced-model"
        claude @args
    }
    finally {
        $env:ANTHROPIC_BASE_URL = $savedUrl
        $env:ANTHROPIC_AUTH_TOKEN = $savedToken
        $env:ANTHROPIC_DEFAULT_SONNET_MODEL = $savedModel
    }
}
```

Configure it as an explicit Claude launcher:

```yaml
summarization:
  backend: claude
  claude:
    executable: claude
    model: null
    launcher_execution: powershell
    launcher_command: claude-alt
```

`model: null` means meeting-notes supplies no `--model`; the function,
endpoint, or Claude settings choose the effective model. The function must be
available in the PowerShell profile loaded by `powershell.exe`. POSIX functions
can use `launcher_execution: posix_shell`.

For a non-Claude agent, use `local_command`. Its default
`request_json_v1` protocol writes one JSON object to stdin containing
`protocol_version`, `task`, `prompt`, `transcript`, `schema`, and `metadata`.
The command must write only the schema-conforming summary object to stdout:

```yaml
summarization:
  backend: local_command
  local_command:
    protocol: request_json_v1
    execution: direct
    command: ["my-meeting-agent", "--json"]
    environment:
      MY_AGENT_TOKEN: ${MY_AGENT_TOKEN}
```

Use `execution: powershell` with `script: my-agent-function` or
`execution: posix_shell` with a trusted shell expression. Existing integrations
that expect only transcript text on stdin can select
`protocol: transcript_stdin_v0`.

