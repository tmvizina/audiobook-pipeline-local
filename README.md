# Local Audiobook Generator

Generate audiobook chapter audio **locally** with Speechify TTS, plus a **light**
repair workflow (regenerate obviously bad chunks and re-stitch). This repo turns
chunked manuscript text into delivered, correctly-named, correctly-tagged chapter
MP3s.

> **Light vs. heavy — read this first.** This repo owns the *cheap local loop*:
> generate → audit → **light** repair → stitch → name + tag. The *expensive*
> path — parallel Whisper over the whole book on a GPU/pod, per-chapter repair
> fan-out, A–F grading at scale — lives in a **separate repo, the Cloud
> Audiobook Repairer**. Keeping them apart stops GPU/pod plumbing from dragging
> into the local loop. If you need heavy refinement, that is not this repo.

---

## What goes in, what comes out

### Inputs (produced by the **Book Writer** repo, not here)

The chunking step belongs to the Book Writer repo — it is the last *writing*
step. This repo **consumes** its output:

- `chunks/chXX_NNNN.txt` — one file per ~1500–1800-char chunk, sentence-safe.
- `chunk_manifest.json` (and a human-readable `chunk_manifest.pretty.json`) —
  the index. Each chunk entry carries its `chunk_id`, `text`, source-file id,
  and a pre-allocated `speechify` block for generated-audio references. Each
  **source file** entry carries `display_name` and `detected_chapter`, which
  drive the final chapter naming.

See `samples/input-chunks/` for a 3-chunk example of exactly this shape.

### Outputs (produced here)

1. **Per-chunk audio with speechmarks** — `chXX_NNNN.mp3` plus a sibling
   `chXX_NNNN.speechmarks.json` (per-word/char timing sidecar).
2. **Stitched chapter audio**, renamed to match the source-text chapter:
   `Chapter NN - Title.mp3`, with the MP3 **album** ID3 tag set to the **book
   title**.

---

## The local pipeline

```
chunks/ + chunk_manifest.json   (from Book Writer repo)
        │
        ▼
  ┌───────────────┐   Speechify TTS, one chunk per request, retry/backoff.
  │   GENERATE    │   Writes _gen/chXX/chXX_NNNN.mp3
  └───────────────┘   + _gen/chXX/chXX_NNNN.speechmarks.json
        │
        ▼
  ┌───────────────┐   Whisper-transcribe each chunk, normalize, fuzzy-align
  │     AUDIT     │   against the source text. Flags missing / repeated /
  └───────────────┘   truncated / garbled passages with confidence scores.
        │             (Surfaces likely defects — never "proves" perfection.)
        ▼
  ┌───────────────┐   LIGHT pass: regenerate only the obviously-bad chunks via
  │ LIGHT REPAIR  │   Speechify, normalize, splice back in. Dry-run by default;
  └───────────────┘   originals opened read-only, output to versioned files.
        │
        ▼
  ┌───────────────┐   Concat the best per-chunk mp3s →
  │    STITCH     │   _gen/chXX/chXX_stitched.mp3
  └───────────────┘
        │
        ▼
  ┌───────────────┐   Rename to "Chapter NN - Title.mp3" (from manifest
  │  NAME + TAG   │   display_name) and set ID3 tags (album = book title).
  └───────────────┘
        │
        ▼
   Delivered chapter MP3
```

The whole loop is driven by the **`audiobook-batch-pipeline`** skill (see
`skills/`). It calls Speechify for generation, dispatches the
`audiobook-audit` skill per chapter, dispatches the
`audiobook-audio-repair-executor` skill for the light repair pass, and stitches.
By default it is **gated**: it stops after producing a deterministic repair plan
so you can inspect before any audio is patched.

---

## Output naming + tagging contract (the important part)

This is the contract the POC proved and this repo preserves. It is verified
against the actual delivered file for this chapter:

| What | Value | Source |
|---|---|---|
| Internal per-chunk mp3 | `_gen/chXX/chXX_NNNN.mp3` | generation |
| Internal speechmark sidecar | `_gen/chXX/chXX_NNNN.speechmarks.json` | generation |
| Internal stitched mp3 | `_gen/chXX/chXX_stitched.mp3` | stitch (keyed on `chapter_id`) |
| **Delivered chapter mp3** | **`Chapter NN - Title.mp3`** | manifest `display_name` / `detected_chapter` |
| ID3 `title` | `Chapter 01 - The First Broken Seal` | = chapter display name |
| ID3 `album` | `The Road Beneath Dragon Wings` | = **book title** |
| ID3 `track` | `3/51` | chapter order / total |

Why: media players key off **album** to group an audiobook into one entity, and
off **filename** (and the track number) for chapter order. Setting both keeps
existing players happy. The internal `chXX_stitched.mp3` name is keyed on the
short `chapter_id`; the *delivery* step renames it to the human chapter name
sourced from the manifest, exactly as the POC's `Finished and named/` directory
shows.

> **Where the rename + tag step runs.** The batch pipeline produces the internal
> `chXX_stitched.mp3` and its assembly sidecar. The final **rename to
> `Chapter NN - Title.mp3`** and the **ID3 album/title/track tags** were a manual
> delivery step in the POC (no script shipped). This repo now **scripts that step**
> with [`scripts/name_and_tag_chapters.py`](scripts/name_and_tag_chapters.py): it
> reads the manifest, finds each `chXX_stitched.mp3`, and writes a named + tagged
> deliverable to `--out-dir` (the stitched originals are never modified). It uses
> ffmpeg if present, else the `mutagen` package.
>
> ```bash
> # preview (writes nothing)
> python scripts/name_and_tag_chapters.py \
>     --manifest chunk_manifest.json --gen-dir _gen \
>     --out-dir "Finished and named" \
>     --album "The Road Beneath Dragon Wings" --dry-run
>
> # do it (title = display_name, album = book title, track = N/total per chapter)
> python scripts/name_and_tag_chapters.py \
>     --manifest chunk_manifest.json --gen-dir _gen \
>     --out-dir "Finished and named" --album "The Road Beneath Dragon Wings"
> ```
>
> Equivalent one-off with raw ffmpeg (what the script does per chapter):
>
> ```bash
> ffmpeg -y -i _gen/ch01/ch01_stitched.mp3 -c copy \
>   -metadata title="Chapter 01 - The First Broken Seal" \
>   -metadata album="The Road Beneath Dragon Wings" \
>   -metadata track="3/51" \
>   "Chapter 01 - The First Broken Seal.mp3"
> ```

### Speechmark sidecar

Speechify returns per-utterance **speechmarks** — word/char timings — alongside
the audio. We keep them as a JSON sidecar **per chunk** (same stem,
`.speechmarks.json` suffix) so downstream tools (and the Cloud Audiobook
Repairer) can map text spans to audio time **without re-transcribing**.

Shape (see `samples/speechmarks/ch07_6_0001.speechmarks.json` for a real one):

```json
{
  "type": "sentence", "start": 0, "end": 23,
  "start_time": 0, "end_time": 4053,
  "value": "Part Two ...",
  "chunks": [
    {"type": "word", "value": "Part", "start": 0, "end": 4,
     "start_time": 0, "end_time": 512},
    {"type": "word", "value": "Two",  "start": 5, "end": 8,
     "start_time": 512, "end_time": 1621}
  ]
}
```

`start` / `end` are character offsets into `value`; `start_time` / `end_time`
are milliseconds into the chunk's audio.

---

## Folder map

```
local-audiobook-generator/
├── README.md
├── PLAN.md                 ← the build guide for this repo
├── DESIGN-DECISIONS.md     ← rationale + open questions
├── skills/                 ← the three Claude skills that drive the loop
│   ├── audiobook-batch-pipeline/      orchestrates generate→audit→light-repair→stitch
│   ├── audiobook-audit/               the QA pass (Whisper transcribe + fuzzy align)
│   └── audiobook-audio-repair-executor/  the LIGHT repair pass
├── scripts/                ← entry points + standalone reference copies
│   ├── self_repair.py                 ★ LOCAL self-repair loop (audit→triage→repair→re-audit→re-stitch)
│   ├── name_and_tag_chapters.py       rename stitched mp3s to "Chapter NN - Title.mp3" + set ID3 album/title/track
│   ├── speechify_lite.py              local Speechify client (per-chunk mp3 + speechmarks)
│   ├── generate_speechify_repairs.py  synthesize repair audio for flagged passages (reference copy)
│   └── update_manifest_from_speechify.py  write generated-audio refs back into the manifest
├── config/
│   └── speechify_config.json          voice/model/url/api_key (key SCRUBBED — fill yours in)
└── samples/
    ├── input-chunks/       2–3 example chunks + a trimmed manifest
    ├── output-example/     per-chunk mp3 name + stitched + final "Chapter NN - Title.mp3"
    └── speechmarks/        one real speechmark JSON
```

> **Note on `scripts/` vs `skills/`.** `scripts/` holds standalone *reference*
> copies. `generate_speechify_repairs.py` imports sibling modules
> (`_common.py`, `speechmark_repair.py`) — to actually *run* the repair
> generator, run it from inside
> `skills/audiobook-audio-repair-executor/scripts/`, where those siblings live.
> `speechify_lite.py` and `update_manifest_from_speechify.py` are self-contained
> (`speechify_lite.py` needs `httpx`; the manifest script is stdlib-only).

---

## Self-repair (local, no cloud)

This repo can **fix its own audio locally** — you do not need the cloud repairer
for the cheap pass. The first-class entry point is **`scripts/self_repair.py`**,
which drives, per chapter:

```
audit (Whisper vs source) → auto-triage → repair (regenerate + splice bad spans)
   → RE-audit → repair again (up to --passes) → re-stitch
```

Existing good audio is **reused** — only flagged spans are regenerated.

```bash
# 1) GATED (default): audit + write the repair PLAN for inspection — patches nothing
python scripts/self_repair.py --prep-root /path/to/audiobook-prep/book-1 \
    --chapters ch08,ch09

# 2) apply the repairs (2 audit→repair passes) then re-stitch
python scripts/self_repair.py --prep-root /path/to/audiobook-prep/book-1 \
    --chapters ch08,ch09 --apply --passes 2

# 3) fully unattended self-repair of the next unprocessed chapters
python scripts/self_repair.py --prep-root /path/to/audiobook-prep/book-1 \
    --autonomous --whisper-model large-v3
```

**Modes:** default is **gated** (plan only, nothing patched); `--apply` patches
automatically; `--autonomous` patches every flagged sentence with strict triage and
self-verifies via A–F grading, escalating only judge-vetoed or grade-D/F repairs.

`self_repair.py` is a thin wrapper over the orchestrator; the underlying pieces are
also runnable directly:

| Need | Run |
|---|---|
| The whole self-repair loop | `scripts/self_repair.py` → `skills/audiobook-batch-pipeline/scripts/batch_pipeline.py` |
| Audit only (find defects, emit report) | `skills/audiobook-audit/audit_audiobook.py --manifest … --audio-dir … --out …` |
| Repair one chapter from a QA report | `skills/audiobook-audio-repair-executor/scripts/repair_executor.py --manifest … --qa-report … --source-text … --audio … --out … [--dry-run│--execute│--full-repair]` |

> Heavy/expensive refinement (parallel Whisper over the **whole book** on a GPU,
> per-chapter repair fan-out at scale) lives in the separate **cloud-audiobook-repairer**
> repo. This local loop is the cheap one that runs on your laptop.

---

## Configuration

Edit `config/speechify_config.json`:

```json
{
  "voice_id": "john-rhys-davies",
  "model": "simba-english",
  "language": "en-US",
  "url": "https://api.speechify.ai/v1/audio/speech",
  "request_delay": 15,
  "timeout": 180,
  "api_key": "REPLACE_WITH_YOUR_SPEECHIFY_API_KEY"
}
```

The API key in this repo is a **placeholder** — put your real Speechify key
here, or (preferred) export `SPEECHIFY_API_KEY` and leave the placeholder.
Token resolution priority in `speechify_lite.py`:
`--token` > `$SPEECHIFY_API_KEY` > `speechify_config.json` → `api_key`.

Requirements: `httpx` (Speechify client), `ffmpeg` + `ffprobe` on PATH
(stitch + tagging), and the audit/repair skills' own deps (Whisper etc. — see
each skill's `requirements.txt` / `SKILL.md`).

---

## Sample-driven walkthrough

Everything below uses only files already in `samples/` — no manuscript or POC
access needed.

1. **Look at the inputs.** Three chunk files and a trimmed manifest:

   ```
   samples/input-chunks/ch01_0001.txt
   samples/input-chunks/ch01_0002.txt
   samples/input-chunks/ch01_0003.txt
   samples/input-chunks/chunk_manifest.pretty.json
   ```

   Open the manifest. The `source_files[0]` entry has
   `"display_name": "Chapter 01 - The First Broken Seal"` and
   `"detected_chapter": "01"` — **this is what drives the final filename.**
   Each `chunks[]` entry has a `chunk_id` (e.g. `ch01_0001`) and the `text`
   that will be synthesized.

2. **Generation produces, per chunk:** `ch01_0001.mp3` and
   `ch01_0001.speechmarks.json`. See:

   ```
   samples/output-example/ch01_0001.mp3                       (a real tiny mp3)
   samples/output-example/ch01_0001.speechmarks.json.placeholder
   samples/speechmarks/ch07_6_0001.speechmarks.json           (real speechmark shape)
   ```

3. **Audit + self-repair** — `scripts/self_repair.py` transcribes each chunk,
   aligns it to its source text, flags likely defects, regenerates only the bad
   spans, re-audits, and re-stitches. Gated by default (plan only); `--apply` or
   `--autonomous` to patch. See **[Self-repair (local, no cloud)](#self-repair-local-no-cloud)**.

4. **Stitch** concatenates the chapter's chunks into the internal
   `ch01_stitched.mp3`:

   ```
   samples/output-example/ch01_stitched.mp3.placeholder
   ```

5. **Name + tag** renames the stitched file to the manifest's `display_name`
   and sets ID3 tags:

   ```
   samples/output-example/Chapter 01 - The First Broken Seal.mp3.placeholder
   ```

   The placeholder records the exact contract: `title` = chapter name,
   `album` = book title, `track` = order/total.

To run the real loop end-to-end on a full manuscript, invoke the
`audiobook-batch-pipeline` skill (its `SKILL.md` documents `--chapters`,
`--speechify-config`, `--auto-apply`, `--autonomous`, `--no-stitch`, etc.).

---

## Where the boundary is, one more time

- **This repo:** local Speechify generation + speechmarks + audit + **light**
  repair + stitch + name/tag. Cheap, runs on a laptop.
- **Cloud Audiobook Repairer (separate repo):** **heavy** refinement — parallel
  Whisper over the whole book, per-chapter repair fan-out, A–F grading at scale,
  GPU/pod plumbing.
