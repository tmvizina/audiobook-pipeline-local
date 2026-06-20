# PLAN — Local Audiobook Generator repo

> Build guide for the worker. READ-ONLY access to the POC; never modify it.

## Constants
- **POC root:** `/Users/tmvizina/RiderProjects/RoadBeneathDragonsWings`
- **Live skills dir:** `~/.claude/skills`
- **This repo root:** `/Users/tmvizina/RiderProjects/Cleaner Split Purpose Repos/local-audiobook-generator`

## Purpose / Inputs / Outputs
- **Purpose:** Generate Speechify audio LOCALLY, plus a LIGHT-pass repair workflow.
  (Heavy/expensive refinement is a separate repo — Cloud Audiobook Repairer.)
- **Inputs:** chunked text + `chunk_manifest.json` from the Book Writer repo
  (`chunks/chXX_NNNN.txt` + manifest).
- **Outputs:**
  - per-chunk audio **with speechmarks**,
  - **stitched chapter audio**, auto-named to MATCH the source-text chapter
    (`Chapter NN - Title.mp3`), with the audio **album tag set to the book title**.

## What to mine from the POC
Skills (copy whole folders, prefer `~/.claude/skills/<skill>`):
| Skill | Source | Role |
|---|---|---|
| audiobook-batch-pipeline | `~/.claude/skills/audiobook-batch-pipeline` (mirror: `tools/`) | orchestrates generate→audit→light-repair→stitch |
| audiobook-audit | `~/.claude/skills/audiobook-audit` | the QA pass (Whisper compare) |
| audiobook-audio-repair-executor | `~/.claude/skills/audiobook-audio-repair-executor` (mirror: `tools/`) | the LIGHT repair pass |

Scripts (copy individual files into `scripts/`):
- `<POC>/tools/audiobook-batch-pipeline/scripts/speechify_lite.py`  ← local Speechify generation
- `<POC>/tools/audiobook-audio-repair-executor/scripts/generate_speechify_repairs.py`
- `<POC>/tools/audiobook-text-prep-chunker/scripts/update_manifest_from_speechify.py`  ← writes generated audio refs back into the manifest

Config:
- `<POC>/audiobook-prep/audiobook-prep/book-1/speechify_config.json`  → copy to `config/speechify_config.json`

## Naming + tagging behavior (must be documented + preserved)
- Internal generation writes `_gen/chXX/chXX_NNNN.mp3` and `_gen/chXX/chXX_stitched.mp3`.
- Final delivery renames the stitched file to the **chapter display name** from the
  manifest: `Chapter NN - Title.mp3` (see `<POC>/Finished and named/` for the exact
  pattern). The `detected_chapter` / `display_name` fields in the manifest drive this.
- The MP3 **album** ID3 tag is set to the **book title**; track/title = chapter name.
- Speechmarks: each chunk produces a JSON speechmark sidecar alongside its mp3.

## Sample artifacts to copy (SAMPLES ONLY)
- **One input chunk set:** copy 2–3 consecutive chunks for one chapter, e.g.
  `<POC>/audiobook-prep/book-1/chunks/ch01_0001.txt` … `ch01_0003.txt` → `samples/input-chunks/`
  plus the matching `chunk_manifest.pretty.json` → `samples/input-chunks/`.
- **One example output naming:** show BOTH a per-chunk audio name and a stitched
  name. You do NOT need real audio bytes — create tiny placeholder files OR copy ONE
  small real example if available:
  - `samples/output-example/ch01_0001.mp3` (or `.placeholder`) — per-chunk
  - `samples/output-example/Chapter 01 - The First Broken Seal.mp3` (or `.placeholder`) — stitched/final
- **The speechmark format:** copy one real speechmark JSON if you can find one under
  `<POC>/audiobook-prep/book-1*/_gen/` ; otherwise write `samples/speechmarks/EXAMPLE.speechmarks.json`
  documenting the shape (chunk id, word/char marks with start times). Prefer a real one.

## Target flattened structure
```
local-audiobook-generator/
  README.md  PLAN.md  DESIGN-DECISIONS.md
  skills/
    audiobook-batch-pipeline/  audiobook-audit/  audiobook-audio-repair-executor/
  scripts/
    speechify_lite.py
    generate_speechify_repairs.py
    update_manifest_from_speechify.py
  config/
    speechify_config.json
  samples/
    input-chunks/     <- 2-3 chunks + manifest
    output-example/   <- per-chunk mp3 name + stitched "Chapter NN - Title.mp3"
    speechmarks/      <- one speechmark JSON
```

## README requirements
Explain: inputs (chunks + manifest from Book Writer); the local pipeline
(generate via Speechify → audit → light repair → stitch → name + tag); the exact
output naming rule (stitched = `Chapter NN - Title.mp3`, album = book title) and the
speechmark sidecar; and a sample-driven walkthrough using `samples/`. State clearly
that HEAVY repair is the Cloud Audiobook Repairer repo, not this one.

## Self-check (Definition of done)
- [ ] 3 skills + 3 scripts + config copied.
- [ ] Sample input chunks + manifest, output naming example (per-chunk + stitched),
      and a speechmark example all present.
- [ ] README documents the naming/album-tag rule and the light-vs-heavy boundary.
- [ ] PLAN.md + DESIGN-DECISIONS.md present. POC untouched.
