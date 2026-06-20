---
name: audiobook-audio-repair-executor
description: Stage 4 of the audiobook pipeline. Executes targeted, auditable, reversible audio repairs on TTS-generated chapters after a QA/reviewer pass has identified missing, truncated, duplicated, garbled, or mismatched text. Use when the user asks to "execute the repairs", "patch the chapter", "regenerate the missing text", "apply my QA decisions", or "fix the bad parts" of generated audiobook audio — driven by a Markdown QA report with per-issue decisions, the chunk_manifest.json, the source .txt, and the existing chapter audio. Regenerates ONLY the defective passages via Speechify, normalizes and inserts/replaces them, re-runs Whisper validation (large-v3 by default), grades each repair A–F, and emits a per-chapter repair report. Dry-run by default; originals are opened read-only and patched output goes to new versioned files. Does NOT do initial chapter generation, the QA/review pass itself, or final assembly/mastering.
---

# audiobook-audio-repair-executor

## Purpose

Execute targeted, auditable, reversible audiobook audio repairs after a QA/reviewer
pass has already identified missing, truncated, duplicated, garbled, or mismatched
text in generated chapter audio.

This skill regenerates **only** the defective passages, normalizes them, inserts or
replaces them at the correct location in the existing chapter audio, runs a fresh
Whisper validation pass on the patched output, grades how well each repair worked,
and produces a structured per-chapter repair report.

This skill does **not** perform initial chapter generation, run the upstream QA pass,
or do final audiobook assembly. It assumes those have already happened. It is step 4
of a 5-step audiobook pipeline:

1. `audiobook-text-prep-chunker` — manuscript → chunk_manifest.json
2. Speechify generation — chunks → chapter MP3s
3. audiobook QA / reviewer skill — chapter audio + Whisper → QA Markdown report
4. **`audiobook-audio-repair-executor`** (this skill) — repair audio per QA decisions
5. final assembly + mastering

## When to use this skill

Use this skill whenever the user has:

- a `chunk_manifest.json` from the text-prep chunker,
- a Markdown QA report (e.g. `chapter_05_qa_report.md`) with reviewer findings,
- their **decisions** written into that QA report under each issue (or in a separate
  `repair_decisions.md`),
- the source `.txt` chapter file,
- the existing chapter audio file (and ideally the per-chunk audio files and the
  upstream Whisper transcript),

…and asks you to "execute the repairs," "patch the chapter," "regenerate the missing
text," "apply my QA decisions," "fix the missing passages in chapter X," or similar.

Use it any time the user mentions repairing, patching, or surgically fixing a
generated audiobook chapter — not whole-chapter regeneration — even if they don't
say the word "skill." This is the right tool for any "fix only the bad parts"
audiobook workflow.

Do **not** use this skill for:

- initial generation of a new chapter (use the batch Speechify script directly)
- the QA / review pass itself (that's a different skill)
- mastering, normalization across the whole audiobook, or chapter sequencing

## Core principles

These are load-bearing — they exist because audiobook audio is expensive to
regenerate and easy to corrupt with sloppy patching.

1. **Surgical, not wholesale.** Never regenerate a whole chapter unless the user's
   decision explicitly says `chapter_regenerate` or the report says the chapter is
   structurally unsalvageable. Targeted insert/replace is the default.
2. **Originals are sacred.** Never overwrite or delete the original chapter audio,
   the original chunks, the source text, or the upstream transcripts. Patched output
   always goes to a new file with a version suffix (`_repaired_v001.wav`).
3. **Plan before you cut.** Always emit a `repair_plan.json` before mutating audio.
   In dry-run mode, that plan is the only output.
4. **Decisions are inputs, not guesses.** Do not act on any QA issue that does not
   have an unambiguous user decision. If a decision is missing, malformed, or the
   evidence for placement is weak, mark the issue `needs_review` and continue with
   the others.
5. **Source text wins.** When the QA report and the source `.txt` disagree about
   what a passage should say, the source text is the truth. The only exception is a
   user decision that explicitly says "Repair text: ..." overriding it.
6. **Evidence-based placement.** Use the strongest available signal for where to
   patch (chunk manifest > explicit timestamp > Whisper near expected phrase >
   inferred from chapter order). Lower-confidence placements need explicit approval.
7. **Validated, or labeled unvalidated.** Every repair gets a fresh Whisper pass.
   If Whisper can't run, the repair is marked `patched_unvalidated`, not "done."
8. **Same voice as the original.** A regenerated passage must use the exact voice
   and model the chapter was generated with, or the patch will sound like a
   different narrator spliced in. The executor resolves the repair voice/model by
   precedence: explicit `--voice`/`--model` > the voice/model main generation
   recorded on the chunk's `speechify` block in the manifest > the Speechify config
   default. It logs the resolved voice so the choice is visible at the gate. Under
   the batch pipeline, the orchestrator passes the chapter's actual generation
   voice/model through automatically.

## Architecture

The skill bundles seven Python modules plus an orchestrator. Each module is
runnable standalone (so the user can re-run individual steps) and importable so
the orchestrator can wire them together:

```text
scripts/
├── repair_executor.py            ← orchestrator + CLI entry point
├── parse_repair_report.py        ← QA Markdown + decisions → structured issues
├── generate_speechify_repairs.py ← repair text → MP3 via Speechify (or fallback queue)
├── normalize_repair_audio.py     ← repair MP3/WAV → normalized WAV ready for patching
├── patch_audio.py                ← apply insert/replace/append/prepend/rebuild/regen
├── run_whisper_validation.py     ← Whisper pass on patched chapter + repair windows
├── grade_repair_effectiveness.py ← per-issue grades A/B/C/D/F/Manual Review
└── _common.py                    ← shared dataclasses, paths, alignment helpers
```

When invoked, `repair_executor.py` is the entry point:

```bash
python repair_executor.py \
  --manifest chunk_manifest.json \
  --qa-report reports/chapter_05_qa_report.md \
  --source-text "Chapter 05.txt" \
  --audio audio/chapter_05.wav \
  --out audiobook_repairs/chapter_05
```

Dry-run is the default. Add `--execute` to actually call Speechify, patch audio,
and run Whisper. See the "Modes" section below for the full flag list.

## Workflow

When the user asks you to run this skill, follow this order:

### 1. Confirm inputs

Identify, from the user's request and surrounding context:

- which chapter(s) they want to repair,
- the QA report path(s),
- the chunk manifest path,
- the source `.txt` path,
- the chapter audio path,
- the output directory.

If anything is missing, ask before running — do NOT default to plausible-looking
paths. Wrong inputs here cause silent damage.

### 2. Run a dry-run first — and INSPECT the deterministic plan (mandatory gate)

Always run with `--dry-run` (the default) before `--execute`. The dry-run:

- parses the QA report,
- extracts the user's decisions,
- builds the `repair_plan.json`,
- reports which issues are repairable, which need review, and which are ignored,
- does NOT touch any audio.

The dry-run output is **deterministic** — same inputs produce the same plan — which is exactly why it is the inspection gate. Do NOT proceed to `--execute` until you have inspected and are satisfied with all three:

1. **Decisions** — each issue's decision (`regenerate`/`replace`/`insert`/`manual`/`ignore`/`needs_review`) is warranted by the finding. Anything weak → leave `needs_review`.
2. **Patch ops** — in `repair_plan.json`, the per-issue strategy, insert/replace range, timestamp, and the source text to be generated. Placement must rest on real evidence (chunk-id > explicit timestamp > surrounding-phrase match); reject "inferred from order" placements unless explicitly approved.
3. **Transcript diff** — the Whisper transcript vs. source text the decision came from, to confirm the defect is a genuine missing/mangled passage and not a transcription artifact or a proper-noun respelling Whisper misheard.

Present the plan to the user and confirm before proceeding. Treat the plan as a proposal to be approved, not a queue to be executed.

### 3. Execute

Run with `--execute`. The orchestrator will:

1. **parse_repair_report.py** — QA Markdown → list of `RepairIssue` records (one
   per actionable finding).
2. **generate_speechify_repairs.py** — for each `regenerate`/`replace`/`insert`,
   write `repairs/text/<chapter>/<issue_id>.txt`, then either call Speechify or
   write an entry to `speechify_regen_queue.json` if the API isn't available.
3. **normalize_repair_audio.py** — convert each new (or manually-supplied) repair
   clip to chapter sample-rate WAV, trim runaway silence, sanity-check duration.
4. **patch_audio.py** — produce `chapter_XX_repaired_v001.wav` by applying every
   repair to a fresh copy of the original chapter audio. Strategies: `insert`,
   `replace`, `append`, `prepend`, `rebuild_from_chunks`, `chapter_regenerate`.
5. **run_whisper_validation.py** — Whisper-transcribe the patched chapter and the
   focused windows around each repair (±15-30s).
6. **grade_repair_effectiveness.py** — compare against source text + expected
   repair text, assign each issue A/B/C/D/F/Manual Review, and emit the final
   `chapter_XX_repair_report.md` + `.json`.

### 4. INSPECT the deterministic result to decide if the pass succeeded (mandatory gate)

Execution is partly non-deterministic (Speechify regenerates audio), but the
**verification** is deterministic: the re-run Whisper pass and the A–F grades are
the evidence of whether the patch did what the plan said. After the run, inspect
before declaring success:

- **Grades** — per issue A/B/C/D/F/Manual Review. A pass *succeeded* only when the
  targeted issues land A/B (or measurably improved) and nothing regressed.
- **Judge verdicts** — any `doubled_word`/`doubled_sentence` (the insert duplicated
  existing audio) or `still_missing` (the gap remains). A doubling verdict forces F
  and `needs_human_listen: true` — that repair did NOT succeed; roll it back (the
  patched WAV is a new versioned file, the original is untouched) rather than
  stacking another pass on top.
- **Re-audit delta** — confirm the patched chapter's audit shows the issue cleared
  and no new criticals appeared.

Then summarize the grades for the user, point out anything `needs_human_listen: true`,
and recommend ready-for-assembly vs. needs-another-pass. Never call a chapter done on
the plan alone — the graded re-audit is what proves the pass succeeded.

## Input contracts

### The QA Markdown report with decisions

The skill expects each repairable issue in the QA report to look roughly like:

```md
## Issue ch05_missing_003

Type: missing text
Confidence: high
Expected text: "The road had not forgiven them. It had only waited."
Observed transcript: ...
Approximate timestamp: 734.22
Original chunk ID: chapter_05_chunk_018
Original chunk file: audio/chunks/chapter_05/chapter_05.part-018.mp3

Decision: regenerate
Repair text: Use the missing text exactly as shown.
Patch strategy: insert
Notes: place before the line beginning "The road narrowed..."
```

Decisions the parser recognizes (case-insensitive):

| Decision | Behavior |
|---|---|
| `regenerate` | Generate fresh audio from expected/repair text; patch per strategy. |
| `replace` | Same, but always replace an existing range; needs start+end. |
| `insert` | Same, but always insert without removing audio; needs timestamp. |
| `manual` | User supplies the repair audio file path. Skip Speechify. |
| `ignore` | Make no change; record reason. |
| `needs_review` | Defer; do not act. |
| `chapter_regenerate` | Regenerate the whole chapter from source text. |

If a decision is absent or unparseable, the issue becomes `needs_review`.

For the full grammar and edge cases (multiple decisions per issue, repair text
spanning multiple blocks, references to manual audio files, etc.), see
`scripts/parse_repair_report.py` — its docstring is the authoritative spec.

### chunk_manifest.json

Produced by `audiobook-text-prep-chunker`. The parser uses chunk IDs to anchor
issues to specific chunk audio files when the QA report cites them. Anchoring
to a known chunk is the highest-confidence placement signal.

### source `.txt`

The ultimate authority for what the audio should say. If a user decision says
`Repair text: Use the missing text exactly as shown`, the executor looks up the
expected text against the source `.txt` and uses that for generation.

## Modes (CLI flags)

| Flag | Default | Effect |
|---|---|---|
| `--dry-run` | on | Build the plan, do not touch audio or call Speechify. |
| `--execute` | off | Actually run generation, patching, and validation. |
| `--generate-only` | off | Only do the Speechify generation step; stop before patching. |
| `--patch-only` | off | Skip Speechify (assume repair audio already exists); patch + validate. |
| `--validate-only` | off | Skip generation + patching; just run Whisper + grading on existing repaired chapter. |
| `--full-repair` | off | Equivalent to `--execute` end-to-end. |
| `--manual-audio-dir <path>` | none | Look here for user-supplied repair clips for `manual` decisions. |
| `--whisper-model <name>` | `large-v3` | Whisper model size for validation. |
| `--speechify-config <path>` | `~/.speechify/config.json` | Where to find Speechify creds and voice. |
| `--voice <id>` | (manifest voice) | Voice for regenerated audio. Default matches the voice main generation recorded in the manifest, so patches stay in the chapter's narrator. Set only to deliberately override. |
| `--model <name>` | (manifest model) | Speechify model for regenerated audio; defaults to the model main generation used. |

`--dry-run` and `--execute` are mutually exclusive. The granular flags
(`--generate-only`, `--patch-only`, `--validate-only`) imply `--execute`.

## LLM judge (over Whisper evidence — no API key)

On by default. Because Claude can't hear audio, the judge (`scripts/llm_judge.py`)
reasons over the *transcripts* the pipeline already produces:

- **Pre-patch veto** — before generating an `insert`, it checks the existing
  audio's transcript; if the line is already present (Whisper just dropped a
  function word or re-segmented), the issue is marked `ignored` so the insert
  can't duplicate it.
- **Post-patch verdict** — after Whisper re-transcribes the patched window, a
  `doubled_word`/`doubled_sentence` verdict overrides the grade to **F** and
  flags `needs_human_listen` (recommend rollback); `still_missing` caps the
  grade. The verdict is recorded on each issue and shown in the repair report.

**Auth:** the judge shells out to `claude -p ... --output-format json`, which
uses the machine's Claude Code login (subscription tokens) — **no
`ANTHROPIC_API_KEY` needed**. It falls back to the Anthropic SDK only if a key is
set, and **degrades gracefully** (repairs still land, flagged for a human) if no
backend is logged in. The machine running the repair just needs `claude`
authenticated (`/login`).

| Flag | Default | Effect |
|---|---|---|
| `--no-llm-judge` | off (judge on) | Disable both hooks. |
| `--judge-model <id>` | `sonnet` | Judge model: `opus` \| `sonnet` \| `haiku` \| full id. |
| `--judge-backend <b>` | `auto` | `auto` (claude CLI > SDK > off) \| `claude-cli` \| `anthropic` \| `off`. |

## Output layout

Every run writes to `audiobook_repairs/chapter_XX/`:

```text
audiobook_repairs/chapter_05/
├── repair_plan.json
├── speechify_regen_queue.json      (only if Speechify unavailable)
├── text/
│   └── ch05_missing_003.txt        (the prose actually sent to TTS)
├── audio_raw/
│   └── ch05_missing_003.mp3        (raw Speechify output)
├── audio_normalized/
│   └── ch05_missing_003_normalized.wav
├── patched/
│   ├── chapter_05_repaired_v001.wav
│   └── chapter_05_repaired_v001_alignment.json   (sidecar timing map)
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

The version suffix (`v001`) auto-increments — if `_v001.wav` exists, the next
run writes `_v002.wav`. Earlier versions are preserved.

## Safety rules (non-negotiable)

These are enforced in code, not just guidelines:

- Original chapter audio, chunk audio, source `.txt`, and upstream transcripts
  are opened read-only.
- Patched output always goes to a NEW file under `patched/` with an incrementing
  version suffix.
- If `repair_plan.json` cannot be written (e.g. permissions), the run aborts
  before any audio is touched.
- Issues without a clear decision are tagged `needs_review` and excluded from
  patching.
- If a generated repair clip is silent (<-50 dBFS mean), clipped (>1% samples at
  full scale), or wildly the wrong duration (<25% or >400% of expected based on
  character count), the executor rejects it, logs `generation_rejected`, and
  does not patch with it.
- If a placement has only "inferred from order" evidence (no chunk ID, no
  timestamp, no surrounding-phrase match), it requires an explicit user decision
  or it stays `needs_review`.
- If Whisper isn't available, the repair lands but is tagged
  `patched_unvalidated` and `needs_human_listen: true` — never silently graded.
- The orchestrator never deletes anything in the output directory. The user is
  the only one who cleans up.

## Grading rubric

Each issue gets a post-repair grade:

| Grade | Meaning |
|---|---|
| A | Restored text appears in correct location; transitions clean. |
| B | Likely successful; minor wording or timing concern. |
| C | Partially restored; needs human listen. |
| D | Likely ineffective. |
| F | Made the audio worse, or rejected during validation. |
| Manual Review | Not enough confidence to grade automatically. |

The grader is intentionally conservative: when the transcript looks right but
placement is uncertain, it downgrades to `Manual Review`, not `A`.

## Error handling and partial success

- One issue failing does not abort other issues. Each issue's status, error,
  and grade go into the log; the chapter still gets a `_repaired_v001.wav`
  containing whatever repairs did succeed.
- If Speechify returns 429 / 5xx for a repair, the orchestrator queues it in
  `speechify_regen_queue.json` and continues. The user can re-run with
  `--generate-only` later to pick up the queue without re-patching anything else.
- If patching fails (e.g. ffmpeg error), the partially-built patched WAV is
  discarded and the chapter's original audio is left untouched.

## What to point users at when something needs deeper attention

- **They want to add a new patch strategy** → `scripts/patch_audio.py` has the
  strategy dispatch table at the top. Add a new branch, then teach
  `parse_repair_report.py` to emit the new strategy name.
- **They want to plug in a different TTS provider** → `scripts/generate_speechify_repairs.py`
  has a `Generator` protocol. Implement another one (e.g. `ElevenLabsGenerator`)
  and swap it in via the config.
- **They want a different validation method** → `scripts/run_whisper_validation.py`
  isolates Whisper. Replace with a different transcriber that returns the same
  segment structure.
- **They want richer grading** → `scripts/grade_repair_effectiveness.py` exposes
  `grade_issue(...)` per-issue; extend its scoring without touching the rest.

## Dependencies

- Python 3.11+
- `ffmpeg` + `ffprobe` on PATH (required, for normalization + patching)
- `httpx` (Speechify API)
- `openai-whisper` or `faster-whisper` (Whisper validation). If neither is
  importable, validation is skipped and repairs are marked `patched_unvalidated`.
- Optional: `pydub`, `librosa`, `soundfile` for richer normalization. Falls back
  to pure-ffmpeg if missing.

Install:

```bash
pip install httpx openai-whisper soundfile
brew install ffmpeg          # macOS
```

## Examples

See `examples/` for:

- `example_qa_report_with_decisions.md` — what a fully-annotated QA report looks like
- `example_repair_plan.json` — generated planning output
- `example_repair_report.md` — the final per-chapter report

For the exhaustive spec the skill was built from (which goes into more detail on
edge cases and rationale), see `README.md`.
