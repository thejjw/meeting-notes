# Review and publish a meeting

[Quickstart](quickstart.md) · [Command reference](commands.md)

Use this workflow for a structured summary with speaker names and editable
clarifications. It assumes [speaker diarization](diarization.md) and a
[structured summarizer](summarization.md) such as Codex or Claude. Skip the
speaker mapping step for recordings without speaker IDs. For transcript-only
jobs, go straight to [output files](#output-files).

## 1. Process the recording

This example uses a Korean filename with spaces:

```powershell
$recording = 'C:\Users\user\Downloads\음성 19800101_1.m4a'
uv run meeting-notes process "$recording"
```

At completion, the command prints a line like:

```text
Pipeline complete.
  Elapsed: 14m 32s
  Audio: 52m 10s (3.6x real-time speed)
  Job: data\meetings\2026-07-28--807b1c9b1dac39f9
```

Copy the exact printed path into `$job`, resolving it from the directory where
you ran `meeting-notes` when it is relative:

```powershell
$job = 'C:\path\to\meeting-notes\data\meetings\2026-07-28--807b1c9b1dac39f9'
```

Do not guess the job directory from the recording name. The directory name also
depends on recording metadata and a content-derived hash.

## 2. Correct speaker names

Open `$job\speakers.yaml`, identify each speaker from the included timestamps and
example utterances, and fill in the `name` values. Then apply the mapping:

```powershell
uv run meeting-notes speakers apply "$job" --map "$job\speakers.yaml"
```

Review the newly published `*_meeting-notes.md` and `*_transcript.md` under
`$job\output\finalized\<generation>\`. If a name is wrong, edit the YAML and
apply it again. See [Correct Speaker Names](#correct-speaker-names) for the YAML
format and diarization requirements.

## 3. Resolve the initial clarifications

Create the first answer sheet:

```powershell
uv run meeting-notes clarify template "$job"
```

Open `$job\clarifications.yaml`, fill in the relevant `answer:` fields or add
general guidance under `comments:`, and publish the corrections:

```powershell
uv run meeting-notes clarify apply "$job"
```

Review the newly published meeting notes and transcript again.

## 4. Repeat clarification review until clear

An apply can correct the transcript and produce a new summary with new or
remaining questions. Regenerate the answer sheet against the current transcript:

```powershell
uv run meeting-notes clarify template "$job" --force
```

`--force` backs up the previous sidecar and preserves existing answers and
comments. If the command reports `No open clarifications found for this job.`,
the loop is complete. Otherwise, review `$job\clarifications.yaml`, fill in the
new or remaining answers, and apply again:

```powershell
uv run meeting-notes clarify apply "$job"
```

Repeat the regenerate, review, and apply cycle until there are no open questions
and the latest meeting notes and transcript pass human review. See
[User Feedback & Terminology Refinement](#user-feedback--terminology-refinement)
for the clarification fields and correction behavior.

## 5. Retain only the final files

Final-only cleanup is irreversible because it removes the manifest, editable
sidecars, JSON, subtitles, and all regeneration artifacts. Preview the exact
selection first:

```powershell
uv run meeting-notes clean "$job" --final-only --dry-run
```

After verifying that the preview retains the correct recording, meeting notes,
and transcript, perform the cleanup:

```powershell
uv run meeting-notes clean "$job" --final-only --yes
```

The job directory now contains exactly those three files. See
[Data Footprint and Cleanup](storage.md) for other cleanup
choices.

## Output Files

A complete structured publication receives a generation directory. Its root stays
human-facing while machine-readable exports and operational metadata live in
named subdirectories:

```text
data/meetings/YYYY-MM-DD-<topic>-<hash>/output/finalized/<generation>/
├── 2026-07-22_topic-name.m4a
├── 2026-07-22_topic-name_meeting-notes.md
├── 2026-07-22_topic-name_transcript.md
├── json/
│   ├── 2026-07-22_topic-name_meeting-notes.json
│   └── 2026-07-22_topic-name_transcript.json
├── subtitles/
│   ├── 2026-07-22_topic-name_transcript.srt
│   └── 2026-07-22_topic-name_transcript.vtt
└── run/
    └── report.md
```

`run/report.md` records concise provenance and stage results. It deliberately
excludes credentials, environment values, prompts, transcript content, raw
subprocess output, and stack traces. Failed attempts retain only a compact
report under `output/runs/<run-id>/report.md`.

With `process --copy-to-input`, the same relative layout is copied beside the
original recording. Existing files are never replaced by an export: a new
copy gets `_02`, `_03`, and so on before its extension. The command prints
the actual paths. In-place recording renaming is a separate naming option.

| File | Description |
|------|-------------|
| `*_meeting-notes.md` | Main human-readable meeting minutes |
| `*_transcript.md` | Timestamped human-readable transcript |
| `json/*.json` | Structured summary and transcript |
| `subtitles/*` | SRT and WebVTT captions |
| `run/report.md` | Sanitized run provenance and concise status |
| `*.m4a`, `*.wav`, etc. | Byte-preserving finalized recording copy |

### Example Output

```markdown
# 2026-07-22 에이전트 설치 및 시범 운영 일정 협의

- 원본 녹음: `recording.m4a`
- 참석자: 홍길동, 김철수, 이영희

## 핵심 요약
- 에이전트 설치 초기에는 현장 참여 지원이 필요하다
- 8월 시범 운영, 9월 본 운영 계획

## 논의 사항
### 설치 초기 지원과 전담자 필요성 (00:00 ~ 01:34)
- 에이전트 사용법 가이드 제공이 필요
- 원격 접속 불가로 현장 방문 필요

## 확정 사항
1. 현장 대응 담당자는 이영희로 배정 (provisional)

## 후속 조치
| 담당자 | 작업 | 기한 | 근거 |
|---|---|---|---|
| 미정 | 이영희를 현장 대응 담당자로 배정 | 미정 | [seg-000051](...) |
```

## Correct Speaker Names

Speaker names can be corrected when diarization is enabled and produced stable
speaker IDs such as `SPEAKER_00`. The automated pipeline normally creates
`JOB_DIR\speakers.yaml` after merging the diarization results. This command
creates or locates it explicitly:

```powershell
uv run meeting-notes speakers template "$job"
```

If the command reports that no stable diarization speaker labels were found,
there are no speaker IDs to map. Configure diarization and rerun from that stage,
as described in [Speaker Diarization](diarization.md), or publish without
speaker attribution:

```powershell
uv run meeting-notes speakers apply "$job" --without-diarization
```

For a diarized job, each entry in `speakers.yaml` includes timestamps, segment
IDs, example utterances, and speaking-time statistics. Use that evidence to
identify the person, then edit only the `name` value:

```yaml
speakers:
  SPEAKER_00:
    name: '김민수'
    segment_count: 58
    total_seconds: 134.5
    examples:
      - timestamp: 00:38:20
        segment_id: seg-001053
        text: 이 연동에 대한 스펙을 잡아놓고 있는데
  SPEAKER_01:
    name: ''
    segment_count: 12
    total_seconds: 22.2
    examples:
      - timestamp: 00:00:23
        segment_id: seg-000007
        text: 설계서도 한번 주신 거 있잖아요.
```

Leave an unknown speaker's name empty. Do not change the `SPEAKER_*` keys,
transcript fingerprint, examples, segment counts, or timestamps. Save the file
as UTF-8, then apply it:

```powershell
uv run meeting-notes speakers apply "$job" --map "$job\speakers.yaml"
```

This does not rerun transcription or diarization. It reuses the merged transcript,
renders named transcript variants, re-summarizes with the mapped participants,
and publishes a new generation under `output\finalized\`. Previous generations
remain available for comparison. To correct another name, edit the same sidecar,
apply again, and review the newest generation before starting clarification
review.

## User Feedback & Terminology Refinement

Automatic Speech Recognition (ASR) may mishear technical terms or leave action item assignees unspecified. Generated meeting notes include a `## 사용자 확인 및 정정` section listing the AI's open questions. Answers are entered in a separate `clarifications.yaml` sidecar file, not in the notes themselves — the notes are regenerated on every apply, so anything typed directly into them would be overwritten.

The answer sheet contains one entry per open question and a `comments:` section:
   ```yaml
   clarifications:
     clarif-000:
       category: asr_correction
       question: '"아르고 시디"로 전사됨. "ArgoCD"가 맞나요?'
       heard_text: 아르고 시디
       suggested_correction: ArgoCD
       evidence: [seg-000012]
       answer: ''
     clarif-001:
       category: missing_info
       question: '"OAuth 전환 작업" 담당자가 미정입니다.'
       evidence: [seg-000045]
       answer: ''
   comments:
     - ''
   ```

Put corrections in `answer:`. Use `comments:` for general guidance, such as
which product a speaker meant. Comments guide the new summary but never trigger
literal text replacement. The [review loop](#4-repeat-clarification-review-until-clear)
preserves both answers and comments.

### How corrections are applied
- **Job-scoped glossary**: `asr_correction`/`term_clarification` answers (e.g. `아르고 시디` -> `ArgoCD`) are saved to `JOB_DIR/glossary.yaml`, scoped to this recording only — not the shared global glossary. `missing_info` answers (owners, dates) are never added to any glossary. `comments:` entries are never added to any glossary.
- **Transcript correction**: the job glossary, layered over the global one, is re-applied to `transcript/transcript.merged.json` and its exported `.md`/`.srt`/`.vtt` variants. Only literal (non-inflected) occurrences of the misheard text are substituted; Korean particle-suffixed occurrences may remain in the raw transcript even after this step.
- **Re-summarization**: the AI summarizer is re-run with the confirmed answers, plus any `comments:`, passed as authoritative/steering context, so the regenerated summary reflects correct terminology even where the literal substitution above didn't apply.
- **New generation published**: results land in a new `output/finalized/<generation>/` directory; the previous generation is marked superseded in `manifest.json`, never overwritten in place.
- **Global promotion (optional)**: once a term proves useful across meetings, promote it explicitly:
  ```bash
  uv run meeting-notes glossary promote JOB_DIR
  ```
  This is the only way terms move from a job glossary into `config/glossary.yaml`, where they'll apply to every future recording.
