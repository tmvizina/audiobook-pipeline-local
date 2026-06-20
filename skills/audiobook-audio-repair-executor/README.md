# audiobook-audio-repair-executor

Step 4 of the audiobook pipeline: targeted, auditable, reversible repair of
generated audiobook chapter audio after a QA pass has already identified
missing, truncated, duplicated, garbled, or mismatched text.

This README is the long-form spec the skill was built from. For the in-context
playbook Claude uses when the skill triggers, see `SKILL.md`. For the actual
code, see `scripts/`.

## Pipeline position

```
1. audiobook-text-prep-chunker           # manuscript → chunk_manifest.json
2. Speechify generation                  # chunks → chapter MP3s
3. audiobook QA / reviewer skill         # chapter audio + Whisper → QA report
4. audiobook-audio-repair-executor       ← THIS SKILL
5. final assembly + mastering
```

## Inputs the skill expects

- `chunk_manifest.json` from the text-prep chunker
- A Markdown QA report (e.g. `chapter_05_qa_report.md`) with the reviewer's
  findings AND the user's decisions written under each issue (see
  `examples/example_qa_report_with_decisions.md`)
- The chapter's source `.txt` file
- The existing chapter audio file
- Optional: existing per-chunk audio files
- Optional: existing Whisper transcript outputs
- Optional: a `--manual-audio-dir` containing user-supplied repair clips for
  issues with `Decision: manual`

## Outputs

A structured directory per chapter:

```text
audiobook_repairs/chapter_05/
├── repair_plan.json                 # the plan; written before any audio is touched
├── speechify_regen_queue.json       # populated when Speechify is unavailable
├── text/
│   └── ch05_missing_003.txt         # exact prose sent to TTS
├── audio_raw/
│   └── ch05_missing_003.mp3         # raw Speechify output
├── audio_normalized/
│   └── ch05_missing_003_normalized.wav
├── patched/
│   ├── chapter_05_repaired_v001.wav
│   └── chapter_05_repaired_v001.alignment.json
├── transcripts/
│   ├── chapter_05_repaired_v001_whisper.json
│   ├── chapter_05_repaired_v001_whisper.txt
│   └── windows/
│       └── ch05_missing_003_window_whisper.json
├── reports/
│   ├── chapter_05_repair_report.md
│   └── chapter_05_repair_report.json
└── logs/
    ├── repair_execution_log.json
    └── repair_execution_log.md
```

## CLI

The orchestrator (`scripts/repair_executor.py`) is the main entry point:

```bash
# Dry-run (default) — build the plan only
python scripts/repair_executor.py \
  --manifest chunk_manifest.json \
  --qa-report reports/chapter_05_qa_report.md \
  --source-text "Chapter 05.txt" \
  --audio audio/chapter_05.wav \
  --out audiobook_repairs/chapter_05

# Execute the full pipeline
python scripts/repair_executor.py \
  --manifest chunk_manifest.json \
  --qa-report reports/chapter_05_qa_report.md \
  --source-text "Chapter 05.txt" \
  --audio audio/chapter_05.wav \
  --out audiobook_repairs/chapter_05 \
  --execute
```

### Modes

| Flag | Behavior |
|------|----------|
| `--dry-run` (default) | Plan only; no audio touched |
| `--execute` / `--full-repair` | Full pipeline end-to-end |
| `--generate-only` | Parse + generate (writes text + raw audio or queue) |
| `--patch-only` | Skip generation; normalize + patch + validate + grade |
| `--validate-only` | Patched file exists; just Whisper + grade |
| `--offline` | Skip Speechify API; queue all generations |

### Tuning

| Flag | Default | Effect |
|------|---------|--------|
| `--whisper-model` | `base.en` | Whisper size; bigger = slower & more accurate |
| `--crossfade-seconds` | 0.04 | Crossfade at every splice point |
| `--speechify-config` | `~/.speechify/config.json` | Where to find creds |
| `--manual-audio-dir` | none | Directory with user-supplied repair clips |

## Decision grammar

Each issue block in the QA report must include a `Decision:` line. The parser
recognizes:

| Decision | Behavior |
|----------|----------|
| `regenerate` | Generate fresh TTS audio and patch per strategy |
| `replace` | Same, but requires explicit start+end timestamps |
| `insert` | Same, but requires an insertion timestamp |
| `manual` | User supplies the repair audio file path |
| `ignore` | Make no change; record reason |
| `needs_review` | Defer; do not act |
| `chapter_regenerate` | Regenerate the whole chapter from source text |

If a decision is missing or unparseable, the issue is downgraded to
`needs_review` rather than guessed at.

## Patch strategies

| Strategy | Use when |
|----------|----------|
| `insert` | Text is missing and surrounding audio is intact |
| `replace` | A specific bad range should be cut and replaced |
| `append` | The ending was clipped |
| `prepend` | The beginning was clipped |
| `rebuild_from_chunks` | Chunk audio is available and chapter can be rebuilt |
| `chapter_regenerate` | Chapter is too damaged for targeted repair |

The parser auto-defaults a strategy based on issue type if none is given:

| Issue type | Default strategy |
|------------|-----------------|
| missing_text, skipped_chunk, partial_omission, silence_gap | `insert` |
| truncated_chunk, clipped_ending | `append` |
| clipped_beginning | `prepend` |
| duplicated_audio, hallucinated_wording, severe_mismatch, bad_pronunciation, corrupted_audio | `replace` |

## Safety invariants (enforced)

1. **Originals are never overwritten.** Patched output goes to
   `patched/<chapter>_repaired_vNNN.wav` with auto-incrementing version.
2. **No audio I/O before `repair_plan.json` is written.** If the plan can't be
   written, the run aborts.
3. **Generated clips are validated.** Silent (<-50 dBFS mean), clipped (>1%
   at full scale), or wildly wrong-duration clips are rejected, not used.
4. **Decision required.** Issues without a parseable decision become
   `needs_review` and are skipped from patching.
5. **Evidence-based placement.** The parser requires at minimum a chunk ID,
   chunk file, or explicit timestamp/range to act on insert/replace. Otherwise
   the issue becomes `needs_review`.
6. **Whisper-validated or labeled unvalidated.** If Whisper can't run, the
   repair is tagged `patched_unvalidated` and `needs_human_listen: true`.
7. **Nothing is deleted.** Output directory is append-only across runs;
   versions stack.

## Grading

After Whisper transcribes the patched chapter and per-issue focused windows
(±20s around each repair), each issue gets:

| Grade | Criteria |
|-------|----------|
| A | Restored text + correct placement + clean transitions |
| B | Restored text + minor concerns |
| C | Partial restoration; human listen recommended |
| D | Likely ineffective |
| F | Worse than original or rejected outright |
| Manual Review | Not enough confidence to grade automatically |

The grader is conservative: high text-match confidence but uncertain placement
yields `Manual Review`, not `A`.

## Dependencies

- Python 3.11+
- `ffmpeg` + `ffprobe` on PATH
- `httpx` (for Speechify)
- `faster-whisper` (preferred) or `openai-whisper` (for validation)

Install:

```bash
pip install httpx faster-whisper
brew install ffmpeg          # macOS
```

If Whisper isn't installed, the executor still runs — patches are produced and
tagged `patched_unvalidated`.

## Architecture

```text
scripts/
├── repair_executor.py            # CLI orchestrator
├── parse_repair_report.py        # QA Markdown → RepairIssue list
├── generate_speechify_repairs.py # repair text → MP3 (or queue file)
├── normalize_repair_audio.py     # MP3/WAV → chapter-matched WAV
├── patch_audio.py                # insert / replace / append / prepend / rebuild / regen
├── run_whisper_validation.py     # full + windowed transcripts
├── grade_repair_effectiveness.py # A/B/C/D/F + report writers
└── _common.py                    # shared dataclasses, paths, ffprobe wrappers
```

Each script is runnable standalone (so the user can re-run any step) and
importable so the orchestrator can wire them together.

## Extending

- **New patch strategy**: add a branch in `patch_audio.py`'s `patch_chapter`
  dispatch, then teach the parser to emit the new strategy name.
- **Different TTS provider**: `generate_speechify_repairs.py` has a
  `Generator` protocol. Implement another (e.g. `ElevenLabsGenerator`) and
  swap it in via the config.
- **Different validator**: replace `run_whisper_validation.py` with another
  module that produces the same transcript JSON shape (engine, model, text,
  segments).
- **Richer grading**: `grade_repair_effectiveness.py` exposes
  `grade_issue(issue, window_transcript, source_text)` per-issue. Tune the
  scoring there.
