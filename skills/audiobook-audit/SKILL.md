---
name: audiobook-audit
description: Stage 3 of the audiobook pipeline. Audits TTS-generated audiobook chunks against the original source text using a three-pass workflow — Whisper transcription, normalization + fuzzy alignment, and consensus/grading. Use this skill when the user wants to find missing sentences, skipped paragraphs, repeated passages, mangled lines, hallucinated transcript fragments, or suspicious timestamp regions across chunked audiobook audio. Emits a per-chunk JSON, a combined `audiobook_audit_report.json`, and a human-readable Markdown summary. Designed to feed downstream triage and repair scripts. Does NOT modify audio, does NOT regenerate anything, and never claims an audiobook is "proven perfect" — it surfaces likely defects with confidence scores and flags ambiguous cases for human review.
---

# audiobook-audit

Stage 3 of the audiobook pipeline:

```
1. audiobook-text-prep-chunker       → chunk_manifest.json + chunks/*.txt
2. Speechify generation              → audio/<chunk_id>.mp3
3. audiobook-audit                   ← this skill
4. triage_repairs.py (stage-2 triage) → repair packages
5. audiobook-audio-repair-executor   → patched chapter audio
```

**Role in the inspection gate.** This skill is read-only and **deterministic** — the same audio + source + Whisper model yield the same findings (temperature 0, beam search, optional consensus second pass). That makes its report the evidence the operator inspects at the repair gate: never apply a repair without first reading the audit finding (and its transcript-vs-source diff) the repair is derived from, and always re-run this audit after a repair to confirm — from fresh deterministic evidence — that the defect cleared and nothing regressed. The audit proposes nothing and patches nothing; it only surfaces defects with confidence scores for a human (or the operating agent) to act on.

## When to invoke

Invoke this skill when the user wants to:

- Validate that generated TTS audio matches the source text.
- Find missing sentences, skipped paragraphs, mangled lines, repeated text, or hallucinated transcript fragments.
- Produce a structured JSON audit report that downstream triage + repair scripts will consume.
- Re-audit a chunk after a regeneration to confirm a defect is gone.

Do **not** invoke this skill to:

- Transcribe audio for any purpose other than QA against existing source text.
- Decide which defects to fix — that's the triage script's job (`triage_repairs.py`).
- Splice or regenerate audio — that's the repair executor's job.

## How to run

```bash
# Pair by basename: chunks/<id>.txt + audio/<id>.mp3
python audit_audiobook.py \
    --source-dir chunks/ \
    --audio-dir  audio/ \
    --out        reports/

# Manifest mode: pair using chunk_manifest.json
python audit_audiobook.py \
    --manifest chunk_manifest.json \
    --out      reports/

# Most powerful model on GPU + consensus second pass
python audit_audiobook.py \
    --source-dir chunks/ --audio-dir audio/ \
    --model large-v3 --device cuda --compute-type float16 \
    --second-whisper-pass \
    --out reports/

# S6 speechmarks (auto: read <chunk>.speechmarks.json next to each audio) give
# flagged issues exact ms localization + an engine-input presence cross-tab.
# --completed-dir stitches each audited chapter into a separate output folder.
python audit_audiobook.py \
    --source-dir chunks/ --audio-dir audio/ \
    --completed-dir completed/ \
    --out reports/
# (--no-speechmarks for Whisper-only; --speechmarks-dir DIR if not beside the audio)
```

## Outputs

```
reports/
  transcripts/
    <chunk_id>.transcript.txt
    <chunk_id>.whisper.json           # full segments + word timestamps
    <chunk_id>.whisper.second.json    # only with --second-whisper-pass
  chunks/
    <chunk_id>.audit.json             # per-chunk audit
  audiobook_audit_report.json         # combined report
  audiobook_audit_summary.md          # human-readable
```

## Three-pass pipeline

1. **Transcribe.** `faster-whisper` with deterministic settings (beam search, temperature 0, configurable VAD). Word-level timestamps preserved when available.
2. **Normalize + align.** Unicode folding, sentence + paragraph segmentation, `rapidfuzz` token-set similarity. Source sentence ↔ best transcript segment, plus a sliding word-window for tight timestamps.
3. **Detect + consensus.** Paragraph-level cross-check; optional second Whisper pass with different settings. Issues classified as `missing_paragraph`, `missing_sentence`, `missing_phrase`, `mangled_sentence`, `repeated_text`, `extra_text`, `low_similarity`, or `timestamp_uncertain`.

## Important non-actions

- Does **not** modify audio.
- Does **not** regenerate, splice, or re-encode.
- Does **not** claim an audiobook is "proven perfect" — every issue has a confidence score and ambiguous cases are flagged `needs_human_review: true`.
- Punctuation differences are intentionally ignored for similarity scoring.
- Proper-noun-only diffs are automatically downgraded one severity tier so TTS pronouncing "Eleanor" as "Elena" doesn't block a release.

## Next step after this skill finishes

Hand the combined report to the triage stage:

```bash
python triage_repairs.py \
    --input reports/audiobook_audit_report.json \
    --out   repair_packages/
```

That's where decisions about which issues are worth fixing get made.
