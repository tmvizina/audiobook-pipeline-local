---
name: audiobook-batch-pipeline
description: End-to-end batch orchestrator for audiobook chapter generation. Processes chapters through generate → audit → propose deterministic repair plan → INSPECTION GATE → apply → re-audit → stitch → per-chapter report. By default it is GATED: it stops after producing the deterministic repair plan (triage decisions + dry-run patch ops + transcript diffs) so the operator inspects the changes before any audio is patched, and inspects the re-audit grades before the pass is accepted as successful. For unattended end-to-end runs use --autonomous, which patches every flagged sentence (strict triage via replace_span) and lets the LLM judge + A–F grading self-verify, escalating only judge-vetoed or grade-D/F repairs to a human. Plain --auto-apply applies the aggressive (less strict) triage automatically. Use when the user wants to "run a batch", "generate the next chapters", "process chapters N–M end-to-end", or asks for the integrated audiobook workflow. Wraps audiobook-text-prep-chunker output, calls Speechify for generation, then dispatches the audiobook-audit and audiobook-audio-repair-executor skills per chapter, and emits a per-chapter report.
---

# audiobook-batch-pipeline

Integrated per-chapter orchestrator. Replaces the manual "generate everything → audit everything → triage → V1 repair → V2 repair → assemble" multi-day workflow with a single loop that processes one chapter at a time and stops after each batch for human review.

**Repairs are gated by default.** Audit findings and triage decisions are *deterministic proposals*, not auto-applied actions. The orchestrator computes them, writes a dry-run repair plan (the exact patch operations) and the supporting transcript diffs, then **stops at the inspection gate** so the operator can inspect the deterministic changes and decide whether the pass should be applied. After a pass is applied, the operator inspects the deterministic re-audit (grades + judge verdicts) to decide whether it actually succeeded before the next pass or stitch. Passing `--auto-apply` restores the old fully-automatic behavior for trusted bulk runs. See **Inspection gate** below.

## Pipeline position

```
1. audiobook-text-prep-chunker            (already-existing, run once for the manuscript)
2. audiobook-batch-pipeline               ← this skill (PIPELINED)
    GENERATION POOL (default 5 workers, one chunk per Speechify request)
        ── generates every chunk across the batch; the moment a chapter's
           chunks are all done it is queued for audit, and the pool races on ──
    AUDIT CONSUMER (single, serial, trails generation — runs in a thread so it
                    doesn't stall the generation workers):
        for each chapter as it finishes generating:
            b. Audit pass 0          (2-pass Whisper consensus, large-v3 on GPU)
            c. Triage → deterministic repair PLAN (decisions + dry-run patch ops + diffs)
            ── INSPECTION GATE ──    default: STOP here; operator inspects & approves
            d. Apply repair pass 1   (only after approval, or immediately under --auto-apply)
            e. Audit pass 1          → inspect re-audit grades: did the pass succeed?
            f. (repeat plan→gate→apply→re-audit per remaining pass)
            g. Stitch final chapter MP3
            h. Emit per-chapter report

Every audit pass runs Whisper twice with different settings and consensus-checks
the results. This catches issues a single pass would miss and downgrades shaky
findings — so the auto-triage decisions and the per-chapter report are working
from sturdier evidence. Pass `--single-pass-audit` if you want faster audits at
the cost of more false positives in the report.
3. Human reads reports, launches more passes if needed.
```

## When to invoke

Invoke this skill when the user wants to:

- "Run the next batch" / "generate chapters 7-11" / "do five chapters"
- Process new chapters end-to-end without manually orchestrating each stage
- Re-run failed chapters from a previous batch
- Get a per-chapter report on how well the auto-generation went

Do **not** invoke this skill to:

- Initial chunking of a manuscript (use `audiobook-text-prep-chunker`)
- One-off audit or repair on a chapter that's already been through the pipeline (use the skills directly)
- Final book assembly across all chapters (use `assemble_chapters.py`)

## How to run

```bash
# Default: next 5 unprocessed chapters from the manifest
python scripts/batch_pipeline.py \
    --prep-root /Users/tmvizina/Desktop/audiobook_prep_output

# Specific chapters
python scripts/batch_pipeline.py \
    --prep-root /Users/tmvizina/Desktop/audiobook_prep_output \
    --chapters ch07,ch08,ch09,ch10,ch11

# Resume / re-run a single chapter
python scripts/batch_pipeline.py \
    --prep-root /Users/tmvizina/Desktop/audiobook_prep_output \
    --chapters ch07 --force

# Dry run (no Speechify, no Whisper, no patching — validates the plan)
python scripts/batch_pipeline.py \
    --prep-root /Users/tmvizina/Desktop/audiobook_prep_output \
    --batch-size 5 --dry-run
```

## Two-machine transcription (large-v3 over git)

The first audit pass is the expensive one (transcribing whole chapters). To run it
at **large-v3** without one machine grinding for hours, transcription is decoupled
from generation and split across the Mac and the CUDA PC (3080 Ti) using **git as
the transport**. The PC carries the heavy share; the Mac runs large-v3 via
**mlx-whisper** (plain faster-whisper on the Mac is CPU-only and slow).

```bash
# 1. Generate ALL first-pass audio for the batch, then stop.
python scripts/batch_pipeline.py --prep-root <prep> --chapters ch07,ch08,ch09,ch10,ch11 \
    --generate-only
git add <prep>/audio && git commit -m "ch07-11 first-pass audio" && git push

# 2. Build the duration-weighted shards (PC-heavy) + per-machine instructions.
python scripts/split_shards.py \
    --audio-dir <prep>/audio/chunks --rel-to <prep> \
    --out <prep>/transcription --machines pc:0.8,mac:0.2
git add <prep>/transcription && git commit -m "transcription shards" && git push

# 3. On EACH machine, after `git pull`, run its shard (auto-picks CUDA / MLX / CPU):
python ../audiobook-audit/transcribe_worker.py \
    --shard <prep>/transcription/shard_pc.json \
    --audio-root <prep> --out <prep>/transcription/transcripts
git add <prep>/transcription/transcripts && git commit -m "transcripts: pc" && git push

# 4. Pull both machines' transcripts, then resume: audit-from-transcripts → repair → stitch.
git pull
python scripts/batch_pipeline.py --prep-root <prep> --chapters ch07,ch08,ch09,ch10,ch11 \
    --transcripts-dir <prep>/transcription/transcripts
```

`split_shards.py` prints the exact per-machine commands (with resolved paths) when
you run it. `--transcripts-dir` is used for the **first** audit pass only — re-audits
after a repair run on the freshly-patched audio and transcribe inline with
`--whisper-model` (default `large-v3`; drop to `small`/`medium` if you want faster
re-audits at lower accuracy on whichever machine runs the resume).

## Triage policy (proposals, not auto-actions)

Each finding from `audiobook-audit` is classified by `auto_triage.py` into a **proposed** decision. Under the default gate these decisions are written to the plan for inspection and **not applied** until approved; only `--auto-apply` turns them into immediate actions. The policy is intentionally more aggressive than `stage4_v2_driver.py` because a human (or the operating agent) reviews the plan before anything is patched:

| Issue type | Decision | Notes |
|---|---|---|
| `missing_paragraph` (source + timestamp) | `regenerate` + insert | Highest confidence repair. |
| `missing_sentence` (source + timestamp) | `regenerate` + insert | High confidence. |
| `missing_phrase` (source + timestamp, ≥ 12 chars) | `regenerate` + insert | Short phrases ignored — they're often cadence loss, not missing audio. |
| `mangled_sentence` (source + range) | `replace` | Highest-risk auto-action; widened range when audit reports zero-width. |
| `low_similarity` (source + range, conf ≥ 0.5) | `replace` | New in batch pipeline; conservative threshold. |
| `repeated_text` (range only) | `replace` with silence | Stutter removal. |
| `extra_text` | deferred | Delete-from-middle isn't supported; human listen. |
| `timestamp_uncertain` | deferred | No actionable placement. |
| Anything with `needs_human_review: true` and proper-noun-only diff | deferred (aggressive) | Patched via `replace_span` under `strict`. |

**`--triage strict`** (used by `--autonomous`) overrides every "deferred" row above *except* `extra_text` and `timestamp_uncertain`/no-span: any flagged sentence with source text and a measured span is patched via `replace_span`. See **Autonomous mode** below for the full when-to-patch policy and why it's safe.

## Inspection gate (default)

Unless `--auto-apply` is passed, the orchestrator does **not** patch audio on its own. For each chapter it runs generate → audit → triage, then writes a **deterministic repair plan** and STOPS at the gate. The operating agent MUST inspect the plan before deciding the pass should be applied, and MUST inspect the re-audit before deciding it succeeded.

**Gate 1 — before applying a pass, inspect the deterministic plan** (`<batch>/<chapter>/repairs_pass1/_gate/`):

1. **Triage decisions** — `gate_plan.md`: every issue's proposed decision (`regenerate`/`replace`/`insert`/`deferred`) and the reason. Confirm each is warranted; downgrade any you don't trust to `ignore`/`needs_review` by editing the chunk's `qa_report.md`.
2. **Repair plan (patch ops)** — each chunk's dry-run `repair_plan.json`: the exact strategy, insert/replace ranges, timestamps, and the source text to be generated. Confirm placements have real evidence (chunk-id > timestamp > phrase-match), not "inferred from order".
3. **Whisper transcript diffs** — the `*.whisper.txt` vs source-text diff each decision is derived from. Confirm the audit actually found a real defect (missing/mangled audio), not a transcription artifact or a proper-noun respelling Whisper misheard.

Only after this inspection do you apply — either re-run the chapter with `--auto-apply`, or apply the approved `qa_report.md` decisions per chunk with the `audiobook-audio-repair-executor` skill (`--execute`).

**Gate 2 — after applying, inspect the deterministic result to decide success** (re-audit + `repair_report.*`):

4. **Re-audit grades & judge verdicts** — the post-patch audit deltas and per-issue A–F grades, plus any `doubled_word`/`doubled_sentence`/`still_missing` judge verdict. A pass *succeeded* only if the targeted issues cleared (or improved) and nothing regressed (no new criticals, no `needs_human_listen: true` from a doubling). If a repair scored F or introduced a doubling, roll it back (the patched WAV is a new versioned file; the original is untouched) rather than stacking another pass on top.

Never report a chapter "done" on the strength of the plan alone — the deterministic re-audit is what tells you the pass did what the plan said it would.

## Autonomous mode (`--autonomous`) — when to patch a flagged chunk

`--autonomous` is the "correct everything that's really wrong, no human stop" mode. It implies **`--triage strict` + `--auto-apply`** *and turns on the holistic LLM reviewer*. The pipeline order is: audit → strict triage proposes a replace_span for every flagged sentence → **holistic LLM review decides approve/ignore** → patch only the approved → re-audit + grade. The decision policy — *the rule for when a flagged chunk gets patched*:

1. **Strict triage proposes, it does not decide.** Strict turns every flagged sentence with a measured span into a `replace_span` proposal (regenerate the sentence, replace its span — can't duplicate, unlike `insert`). But proposing ≠ patching.
2. **The holistic LLM reviewer is the decider** (`holistic_review.py`). ONE `claude` call per chapter reads ALL the chapter's flags at once (source vs. Whisper transcript) and returns approve/ignore per issue. It ignores the artifact classes that deterministic similarity can't: **pronunciation respellings** (the source says `OO-long TIM-ber-nips`, the audio is correct, Whisper hears `Oolong Timber Nips` — *every respelled name flags falsely*), hyphenated compounds (`Sword-work`→`Swordwork`), US/UK spelling (`Armor`/`Armour`), homophones, re-segmentation. It approves genuine defects (missing clause, garbled content word, real stutter). Seeing the whole chapter lets it catch the *pattern*, which a per-issue check can't. **Only approved sentences are regenerated.**
3. **Reviewer unavailable → SKIP repairs.** If `claude` isn't reachable/authed, the reviewer can't run — and blind-regenerating all flags **regresses** (measured: ch01 went 7→15 issues because the artifact flags can't be cleared by regeneration and the new TTS takes diverge more). So when the reviewer is unavailable the chapter is **generated + audited only**; flagged chunks are left reported, nothing is patched. It does NOT fall back to blind regeneration.
4. **Post-patch self-verify.** The per-issue `llm_judge` still runs post-patch (`doubled_*`/`still_missing` → grade F, `needs_human_listen`), and the deterministic re-audit confirms the flag cleared. Only judge-vetoed / grade-D-F / still-flagged items escalate.

**Enabling the unattended reviewer.** The reviewer shells out to `claude -p` using the machine's Claude Code login (subscription tokens, no API key). On Windows it auto-discovers the desktop app's bundled `claude.exe`, but that binary has its **own** auth — run it once and `/login` (or set `ANTHROPIC_API_KEY`) or the reviewer stays unavailable and `--autonomous` will skip repairs.

Without `--autonomous`, the orchestrator stops at the **Inspection gate** and the *operating agent reads the audit report and approves/ignores each replacement by hand* — the same holistic review, done by the agent in the loop. This is the path to use when the unattended `claude` CLI isn't logged in.

## Per-chapter report

After each chapter, the orchestrator writes `final/<chapter>_run_report.md`:

```
# Chapter ch07 — Batch Run Report

Status: GOOD | NEEDS_REVIEW | FAILED
Duration: 23.4 min · Chunks: 38 · Chunks patched: 7

## Issue trajectory
| Pass     | Critical | Major | Minor | Auto-repaired |
|----------|----------|-------|-------|---------------|
| Initial  | 2 | 5 | 11 | 4 |
| After P1 | 1 | 2 | 11 | 1 |
| After P2 | 0 | 1 | 11 | (final) |

## Auto-repairs by grade
A: 5  B: 1  C: 0  D: 0  F: 0  Manual Review: 0

## Remaining issues (deferred to human listen)
- ch07_0023 mangled_sentence, confidence 0.41
- ch07_0031 low_similarity, confidence 0.55

## Recommendation
Ship as-is. Two minor issues remain, both flagged for your ear.
```

Status is computed from final pass:
- `GOOD`: 0 critical, ≤ 1 major remaining
- `NEEDS_REVIEW`: 1+ critical OR 2+ major remaining
- `FAILED`: stitching failed or > 30% of chunks failed generation

## Output layout

```
<prep-root>/
  batches/
    20260613_173002_ch07-ch11/
      ch07/
        audit_pass0/   audiobook_audit_report.json + summary.md
        repairs_pass1/ <chunk_id>/{qa_report.md, patched/, transcripts/, reports/}
        audit_pass1/
        repairs_pass2/
        audit_pass2/
        final/
          ch07.mp3
          ch07_run_report.md
        run_log.json
      ch08/ ... ch11/
      batch_summary.md
      batch_log.json
```

The original `audio/chunks/<chunk_id>.mp3` paths are still updated by the generation step (so resume works across batches). Patched audio lives under each batch's `repairs_pass{N}/` directory.

## Safety rules

- **Idempotent at the chapter level.** If `final/<chapter>.mp3` exists, the chapter is skipped unless `--force`.
- **Generation is resume-safe.** Existing `<chunk_id>.mp3` chunks are honored unless `--overwrite-gen`.
- **Repair never overwrites original chunks.** All patched audio goes to versioned files under `repairs_pass{N}/`.
- **A bad chapter does not abort the batch.** The orchestrator records the failure and moves on; you'll see it in `batch_summary.md`.
- **Speechify rate-limit aware.** Inherits the 900s-cap exponential backoff from `speechify_batch_tts.py`.
- **Pronunciation preflight.** The pipeline checks `chunk_manifest.json`'s `settings.pronunciation_guide_loaded` flag before generating any audio. If the manifest was built without a narrator pronunciation guide, the pipeline aborts with exit code 2 and tells you how to fix it. Bypass with `--skip-pronunciation-check` if the manuscript genuinely needs no narrator overrides. This ensures the chunker variant the user happened to run wired in the pronunciation guide before Speechify reads the chunks literally.

## CLI flags

| Flag | Default | Effect |
|---|---|---|
| `--prep-root <path>` | `audiobook-prep/book-1-simba-3.0` | Directory containing `chunk_manifest.json` and `chunks/`. Defaults to the current simba-3.0 prep; override for the older `book-1/`, the prequel, or Book 2. |
| `--chapters ch07,ch08,...` | (next unprocessed) | Explicit chapter IDs to run. |
| `--batch-size N` | 5 | When `--chapters` is not set, run the next N unprocessed chapters. |
| `--start-after chXX` | (auto) | When auto-picking, start after this chapter. |
| `--max-repair-passes N` | 2 | Number of audit→repair passes per chapter. |
| `--gen-concurrency N` | 5 | Speechify generations in flight at once (one chunk per request). A shared pool generates the whole batch; the audit consumer trails serially behind it. Raise/lower to match your Speechify plan's concurrent-connection limit (leave headroom — the audit runs alongside generation). |
| `--autonomous` | off | Patch-all-flagged, no human stop. Implies `--triage strict` + `--auto-apply`; the LLM judge + grading self-verify and only failures escalate. See **Autonomous mode**. |
| `--auto-apply` | off (gated) | Apply repairs automatically without stopping at the inspection gate. **Off by default**: the orchestrator stops after writing the deterministic repair plan so the operator inspects the changes before patching, and inspects the re-audit before accepting the pass. Pass this only for trusted bulk runs. |
| `--triage conservative\|aggressive\|strict` | aggressive | `strict` patches every flagged sentence with a measured span via `replace_span` (the "all flagged → patched" policy); `aggressive` also proposes low_similarity/repeated_text; `conservative` is missing/mangled only. |
| `--whisper-model name` | large-v3 | Whisper model for audit. |
| `--single-pass-audit` | off | Disable 2-pass Whisper consensus on each audit (faster but noisier). |
| `--voice id` | john-rhys-davies | Speechify voice. |
| `--speechify-config <path>` | `<prep-root>/speechify_config.json` | Where to find Speechify creds. |
| `--force` | off | Re-run even if `final/<chapter>.mp3` exists. |
| `--overwrite-gen` | off | Re-generate chunks even if they exist. |
| `--dry-run` | off | Plan only; no API, no Whisper, no patching. |
| `--no-stitch` | off | Skip final assembly (debug). |
| `--skip-pronunciation-check` | off | Bypass the preflight that the manifest was built with a pronunciation guide. Use only when the manuscript needs no narrator pronunciation overrides. |

## Resilience: resume ledger + supervisor

The audit phase loads `large-v3` on the GPU; a native fault in `ctranslate2`/CUDA can kill the process with no Python traceback. Three layers make a long run survive that:

- **Resume ledger** — `<prep-root>/audit_state.json` records each chapter the moment it finishes (audit → review → repair → stitch). On any restart, chapters already marked done are **skipped**, so the run advances *past* a crash point instead of re-auditing from the first chapter and re-crashing on it. `--force` re-does everything regardless.
- **Per-chapter retry** — a soft failure (audit subprocess returns no report, transient error) is retried once with a brief GPU cooldown before the chapter is marked failed and the batch moves on. One bad chapter never stops the run.
- **`faulthandler`** — both `batch_pipeline.py` and `audit_audiobook.py` dump every thread's stack on a native crash (to stderr and `scripts/_crash.log`), so silent deaths become diagnosable.

**For unattended whole-book runs, drive it through the supervisor**, which relaunches after any abnormal exit until every chapter is in the ledger:

```bash
python supervise_audit.py --prep-root audiobook-prep/book-1 \
    --autonomous --max-repair-passes 1 --single-pass-audit --gen-concurrency 5
```

The supervisor owns `--prep-root`, `--chapters` (default: all in the manifest), `--max-restarts`, `--cooldown`; every other flag is passed through to `batch_pipeline.py`. Each iteration it runs only the not-yet-done chapters, so combined with the ledger the book finishes across as many restarts as the crashes require. It detects a no-progress crash loop (a chapter that dies deterministically) and surfaces it rather than spinning forever.

## Dependencies

- Everything `audiobook-audit` needs (`faster-whisper`, `rapidfuzz`, `ffmpeg`)
- Everything `audiobook-audio-repair-executor` needs
- `httpx` (Speechify API)
- `ffmpeg` on PATH

## How chapter ID is derived

Reads `chunk_manifest.json`. Each chunk has a `source_file_id` like `ch07`. The pipeline groups chunks by that ID; the chapter ID and the output filename use the same value.

## What "next unprocessed" means

A chapter is considered processed if `batches/*/<chapter>/final/<chapter>.mp3` exists in **any** batch directory under `<prep-root>/batches/`. The orchestrator scans for completed chapters and picks the next N that haven't been done.
