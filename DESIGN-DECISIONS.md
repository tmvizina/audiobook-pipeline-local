# DESIGN DECISIONS — Local Audiobook Generator repo

Persisted rationale. Not build steps.

## Scope boundary: LIGHT repair only
This repo owns local generation + a *light* repair pass (regenerate obviously bad
chunks, re-stitch). Expensive multi-pass refinement (parallel Whisper over the whole
book, per-chapter repair fan-out, A–F grading at scale) is the **Cloud Audiobook
Repairer** repo. Keeping them separate stops the cheap local loop from dragging in
GPU/pod plumbing.

## Why the chunker is NOT here
Chunking belongs to the Book Writer repo (it's the last writing step). This repo
*consumes* chunks + manifest. The only manifest-touching script kept here is
`update_manifest_from_speechify.py`, which writes generated-audio references back
into the manifest after generation — that's an audio concern, so it lives here.

## Output naming + tagging (the important contract)
- Stitched chapter file is renamed from the internal `chXX_stitched.mp3` to the
  human chapter name `Chapter NN - Title.mp3`, sourced from the manifest's
  `display_name` / `detected_chapter`. This matches `Finished and named/` in the POC.
- MP3 album ID3 tag = book title so every chapter groups under one audiobook in
  players. Track title = chapter name.
- Rationale: the POC proved that players key off album for audiobook grouping and
  off filename for chapter order; preserving both keeps existing players happy.

## Speechmarks
Speechify returns per-utterance speechmarks (timing for words/chars). We keep them as
a JSON sidecar per chunk so downstream tools (and the cloud repairer) can map text
spans to audio time without re-transcribing.

## Samples policy
Real audio is large; we copy at most ONE tiny real mp3 example, otherwise use
`.placeholder` files whose NAMES demonstrate the convention. The point of the sample
is the naming/tagging rule, not the bytes.

## Deliberately left out
- `cloud_gpu_audit/` (heavy path) → Cloud Audiobook Repairer.
- Full `_gen/`, `batches/`, `audited/`, `_stitched_unaudited/` working trees from the
  POC — these are run artifacts, not source.

## Changes applied during polish (2026-06-20)
- **Scripted the rename + ID3 tag step** (was manual in the POC) as
  `scripts/name_and_tag_chapters.py`. It reads the manifest's `source_files`
  (`source_file_id`, `display_name`), locates each `chXX_stitched.mp3` under
  `--gen-dir`, and writes `<display_name>.mp3` to `--out-dir` with ID3
  `title=display_name`, `album=<--album book title>`, `track=N/total`, plus optional
  `artist` and `genre=Audiobook`. Stitched originals are never modified. Engine is
  ffmpeg if on PATH, else `mutagen`. Dry-run supported.
- Verified end-to-end: dry-run reports missing stitched audio; a real ffmpeg pass on
  the sample produced `Chapter 01 - The First Broken Seal.mp3` with
  title/album/track/artist/genre confirmed via `ffprobe`.
- **Made local self-repair first-class** with `scripts/self_repair.py` — a thin
  wrapper over `skills/audiobook-batch-pipeline/scripts/batch_pipeline.py` scoped to
  repairing ALREADY-generated chapters (audit → auto-triage → repair → re-audit →
  re-stitch; existing good audio reused). Gated by default; `--apply` →
  `--auto-apply`, `--autonomous` → `--autonomous`; `--passes` → `--max-repair-passes`.
  The full repair toolkit already existed (repair_executor.py + audit package); this
  just gives it one discoverable entry point and a README section. The capability is
  intentionally the *light/cheap* loop — heavy GPU refinement stays in the
  cloud-audiobook-repairer repo.
- Verified: `self_repair.py` compiles, `--help` works, and it correctly locates +
  invokes the orchestrator (a bogus `--prep-root` surfaces batch_pipeline's own
  "Manifest not found", proving the chain is wired).

## Open questions
- Speechify auth/config lives in `speechify_config.json`; confirm no secrets are
  copied verbatim (scrub API keys to placeholders in the sample if present).
- Should album art be set alongside the album tag? Not in POC scope yet.
