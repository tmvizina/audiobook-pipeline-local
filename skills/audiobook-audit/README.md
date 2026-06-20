# audiobook-audit

Three-pass QA pipeline for TTS-generated audiobook chunks. Transcribes each
audio chunk with Whisper, compares the transcript to the matching source text,
and emits a JSON repair report that a downstream splice script can act on.

> **Design principle.** This script is conservative on purpose. It cannot
> *prove* an audiobook is perfect. What it can do is catch likely defects
> (missing sentences, skipped paragraphs, repeated text, mangled lines,
> hallucinated extras), assign a confidence score, and clearly separate
> "regenerate this clip" from "a human should listen."

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`faster-whisper` will pull in CTranslate2; on CUDA you'll typically also want a
matching `cuDNN` install. CPU works fine for `tiny`/`base`/`small` models.

---

## Folder layout

The script supports two input modes.

**Mode A — automatic pairing by basename:**

```
project/
  chunks/
    ch00_0037.txt
    ch00_0038.txt
    ch01_0001.txt
  audio/
    ch00_0037.mp3
    ch00_0038.mp3
    ch01_0001.mp3
```

**Mode B — explicit manifest:** see `examples/manifest.example.json`.

Outputs land under `--out`:

```
reports/
  transcripts/
    ch00_0037.transcript.txt      # plain text
    ch00_0037.whisper.json        # full segments + word timestamps
    ch00_0037.whisper.second.json # only when --second-whisper-pass
  chunks/
    ch00_0037.audit.json          # per-chunk audit
  audiobook_audit_report.json     # combined report (schema below)
  audiobook_audit_summary.md      # human-readable summary
```

---

## Usage

```bash
# Pair by basename
python audit_audiobook.py --source-dir chunks/ --audio-dir audio/ --out reports/

# Manifest
python audit_audiobook.py --manifest manifest.json --out reports/

# Larger model on GPU
python audit_audiobook.py --source-dir chunks/ --audio-dir audio/ \
    --model medium --device cuda --compute-type float16 --out reports/

# Add a second Whisper pass for consensus (slower, higher confidence)
python audit_audiobook.py --source-dir chunks/ --audio-dir audio/ \
    --second-whisper-pass --out reports/
```

### Useful flags

| Flag | Default         | Purpose |
| --- |-----------------| --- |
| `--model` | `medium`        | Whisper model size. |
| `--device` | `auto`          | `cpu` / `cuda` / `auto`. |
| `--compute-type` | `auto`          | `int8`, `float16`, `auto`, etc. |
| `--language` | `en`            | Force language code. |
| `--beam-size` | `5`             | Whisper beam search width. |
| `--temperature` | `0.0`           | Deterministic by default. |
| `--no-vad` | off             | Disable Whisper's VAD filter. |
| `--no-word-timestamps` | off             | Skip word timestamps (faster). |
| `--second-whisper-pass` | on              | Run a second pass with different settings for consensus. |
| `--sentence-threshold` | `0.78`          | Below this → "missing". |
| `--paragraph-threshold` | `0.82`          | Below this → paragraph flagged. |
| `--mangled-low` / `--mangled-high` | `0.45` / `0.78` | Mangled-sentence similarity band. |
| `--repair-confidence` | `0.75`          | Confidence floor for `needs_repair: true`. |
| `--min-missing-phrase-chars` | `12`            | Shorter sentences → review, never auto-repair. |
| `--limit N` | `0`             | Process only the first N chunks. |

---

## What gets detected

| Type | Trigger |
| --- | --- |
| `missing_sentence` | Source sentence has no transcript match above `--sentence-threshold`. |
| `missing_phrase` | Same as above, but the source sentence is too short to safely auto-repair. |
| `missing_paragraph` | Paragraph similarity below `--paragraph-threshold` **and** majority of its sentences also missing. |
| `mangled_sentence` | Similarity falls inside `[--mangled-low, --mangled-high)`. |
| `repeated_text` | Two consecutive transcript segments are ≥0.92 similar to each other, or one source sentence wins two non-adjacent transcript segments. |
| `extra_text` | Transcript segment that doesn't match any source sentence (likely hallucination). |
| `low_similarity` | Whole-chunk overall similarity is low and nothing more specific fired. |
| `timestamp_uncertain` | Reserved for future use; current code marks timestamps via `timestamp_confidence`. |

### Timestamp confidence

| Value | Meaning |
| --- | --- |
| `exact` | Derived directly from a Whisper segment / word window. |
| `approximate` | One side anchored, other inferred from chunk bounds. |
| `insertion_point` | Both neighbors matched — start/end are the gap between them. |
| `unknown` | No anchors; bounds default to the whole chunk. |

### Severity policy

- **critical**: missing paragraph or skipped multi-sentence run.
- **major**: missing single sentence, repeated text, very low whole-chunk
  similarity, or low-mid mangled sentence.
- **minor**: small wording differences, mid-high mangled sentence, short
  extras, proper-noun-only diffs.

Proper-noun-only diffs (set-difference is exclusively Title-Cased tokens) are
automatically downgraded one severity level — TTS pronouncing "Eleanor" as
"Elena" should not block a release.

### `needs_repair` vs `needs_human_review`

- `needs_repair: true` only when confidence ≥ `--repair-confidence` *and*
  severity is at least `major`.
- Everything else with evidence becomes `needs_human_review: true`.
- Short missing phrases never auto-repair; cadence loss and TTS prosody quirks
  produce too many false positives.

---

## Combined report schema

See `examples/audiobook_audit_report.example.json`. Top-level shape:

```jsonc
{
  "project": "audiobook_audit",
  "created_at": "ISO-8601 timestamp",
  "settings": { /* ReportSettings */ },
  "summary": { /* counts */ },
  "chunks": [
    {
      "chunk_id": "ch00_0037",
      "source_file": "...",
      "audio_file": "...",
      "duration_seconds": 0.0,
      "status": "passed | flagged | failed",
      "overall_similarity": 0.0,
      "issues": [ /* Issue[] */ ]
    }
  ]
}
```

Per-issue fields exactly match the prompt's schema: `issue_id`, `type`,
`severity`, `confidence`, `needs_repair`, `needs_human_review`, `source_text`,
`transcript_text`, `context_before`, `context_after`,
`estimated_start_seconds`, `estimated_end_seconds`, `timestamp_confidence`,
`recommended_action`, `notes`.

---

## Known limitations

- **Whisper itself is fallible.** Missing-sentence detection can fire when the
  audio is fine but the transcript is wrong. The second-pass consensus mode
  helps, but always sample-listen flagged chunks before auto-regenerating.
- **Numbers, currency, and dates are not spelled-out-normalized in v1.**
  "$3.50" vs. "three dollars and fifty cents" will look mangled. Patch
  `normalize.py` to add this if your source uses raw numerals.
- **Punctuation differences are intentionally ignored** for similarity, but
  they may still leak into hallucination detection. False positives there
  trend toward `minor` severity.
- **TTS prosody quirks** (slightly different sentence boundaries, breath
  pauses) can register as low-confidence mangled sentences. Increase
  `--mangled-low` if your TTS is noisy.
- **Long-form audio.** This pipeline assumes per-chunk transcription; running
  one Whisper call over a full chapter increases hallucination risk and
  weakens timestamp anchoring across the chunk boundary.
- **Repeated-text detection is heuristic.** Legitimate repetition in the
  source ("Run! Run!") may register; severity stays `major` so a human can
  confirm before regenerating.

---

## Project layout

```
audiobook-audit/
  audit_audiobook.py
  requirements.txt
  README.md
  src/audiobook_audit/
    __init__.py
    cli.py
    models.py
    transcribe.py
    normalize.py
    align.py
    detect.py
    report.py
    utils.py
  examples/
    manifest.example.json
    audiobook_audit_report.example.json
```

---

## Roadmap (intentionally out of scope for v1)

- Number/currency/date spelling normalization.
- Phoneme-level mispronunciation detection (beyond proper-noun heuristic).
- Optional LLM judge pass for ambiguous mangled sentences.
- Direct integration with a `repair_audiobook.py` splice script that consumes
  this report.
