#!/usr/bin/env python3
"""
patch_audio.py

Build the repaired chapter audio by applying each planned repair to a fresh
copy of the original chapter file.

Patch strategies
----------------
    insert              — splice the repair clip in at `estimated_timestamp`
    replace             — cut [range_start, range_end] and splice in the clip
    append              — concatenate the clip to the end
    prepend             — concatenate the clip to the beginning
    rebuild_from_chunks — assemble the chapter from chunk files (with the
                          defective chunks replaced by their normalized repairs)
    chapter_regenerate  — treat the whole chapter as one big regenerate
                          (combines repair clip(s) + a fresh whole-chapter render
                          if one was provided; otherwise just concatenates the
                          available repairs in order)

Safety
------
- Original chapter audio is opened read-only. The patched output is written to
  patched/<chapter>_repaired_v00N.wav with an auto-incrementing version.
- An alignment sidecar JSON records every cut + insert location so a later
  audit can reconstruct what changed and recompute downstream timestamps.
- When multiple repairs land at nearby timestamps, we apply them in chapter
  time order and track the cumulative time delta so each repair's claimed
  timestamp is interpreted relative to the original chapter, not the
  progressively-mutating output.
- ffmpeg concat filter is used for all splices so the output is a single
  re-encoded stream (no glitchy MP3 frame-boundary concat).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, field
from math import isnan
from pathlib import Path

from _common import (
    RepairIssue, OutputLayout,
    have_ffmpeg, probe_audio,
    load_chunk_manifest, find_chunk_in_manifest,
    read_json, write_json,
    info, warn, err, now_iso,
)


# Crossfade duration at every splice point, in seconds. Small enough that
# narration cadence isn't audibly affected; large enough to suppress click
# artifacts at the join.
DEFAULT_CROSSFADE_SECONDS = 0.04

# A `replace` clip this many times longer than the span it removes means the
# audit's span was almost certainly wrong (e.g. it pointed at one word but the
# regenerated clip is a whole sentence). Rather than balloon the timeline and
# risk re-introducing the duplication we're trying to kill, keep the original
# audio for that region and flag the issue for a human / the LLM judge.
MAX_REPLACE_DURATION_RATIO = 2.5


# ---------------------------------------------------------------------------
# Alignment record
# ---------------------------------------------------------------------------

@dataclass
class AlignmentEvent:
    issue_id: str
    strategy: str
    original_start: float = float("nan")   # seconds in the ORIGINAL chapter
    original_end: float = float("nan")
    inserted_duration: float = 0.0
    removed_duration: float = 0.0
    patched_start: float = float("nan")    # seconds in the PATCHED chapter
    patched_end: float = float("nan")
    crossfade_seconds: float = 0.0
    note: str = ""


@dataclass
class AlignmentReport:
    original_audio: str
    patched_audio: str
    original_duration: float
    patched_duration: float
    events: list[AlignmentEvent] = field(default_factory=list)


# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def _ffmpeg_segment(src: Path, start: float, end: float, dst: Path,
                    sample_rate: int, channels: int) -> None:
    """Extract [start, end) from src into a WAV at the chapter's SR/channels."""
    if end <= start:
        raise ValueError(f"Invalid segment {start}..{end}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-to", f"{end:.3f}",
        "-i", str(src),
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _ffmpeg_head(src: Path, end: float, dst: Path,
                 sample_rate: int, channels: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-to", f"{end:.3f}",
        "-i", str(src),
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _ffmpeg_tail(src: Path, start: float, dst: Path,
                 sample_rate: int, channels: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-i", str(src),
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _ffmpeg_concat_with_crossfade(parts: list[Path], dst: Path,
                                  crossfade: float,
                                  sample_rate: int, channels: int) -> None:
    """Concat WAV parts with acrossfade at each join."""
    if not parts:
        raise ValueError("Nothing to concat")
    if len(parts) == 1:
        # Just copy through
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(parts[0]),
             "-ar", str(sample_rate), "-ac", str(channels),
             "-c:a", "pcm_s16le", str(dst)],
            check=True, capture_output=True,
        )
        return

    # Build filter_complex with chained acrossfades.
    inputs: list[str] = []
    for p in parts:
        inputs += ["-i", str(p)]

    filter_parts: list[str] = []
    last_label = "[0:a]"
    for i in range(1, len(parts)):
        next_label = f"[{i}:a]"
        out_label = f"[x{i}]"
        if crossfade > 0:
            filter_parts.append(
                f"{last_label}{next_label}acrossfade=d={crossfade:.3f}:c1=tri:c2=tri{out_label}"
            )
        else:
            filter_parts.append(f"{last_label}{next_label}concat=n=2:v=0:a=1{out_label}")
        last_label = out_label
    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", last_label,
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# Patch strategy implementations
# ---------------------------------------------------------------------------

def _patch_insert_or_replace(
    chapter_audio: Path,
    patched_path: Path,
    issues_in_order: list[RepairIssue],
    work_dir: Path,
    sample_rate: int,
    channels: int,
    crossfade: float,
) -> list[AlignmentEvent]:
    """Handle insert + replace by building a linear timeline of cuts.

    Each issue with strategy `insert` produces an insertion at its timestamp;
    each `replace` produces a (start, end) removal plus the replacement. We
    then walk the original chapter in time order, emitting [unchanged segment,
    repair clip, unchanged segment, repair clip, ...] in a single concat with
    crossfades.
    """
    chapter_duration = probe_audio(chapter_audio)["duration"]
    work_dir.mkdir(parents=True, exist_ok=True)

    # Collect cut points
    cuts: list[tuple[float, float, RepairIssue]] = []  # (start, end, issue)
    for issue in issues_in_order:
        if issue.patch_strategy == "insert":
            ts = issue.estimated_timestamp
            if isnan(ts):
                issue.add_warning("insert: no timestamp at patch time; skipping")
                issue.status = "error"
                issue.error = "patch: missing insertion timestamp"
                continue
            cuts.append((ts, ts, issue))   # zero-width cut = insert
        elif issue.patch_strategy == "replace":
            s, e = issue.range_start, issue.range_end
            if isnan(s) or isnan(e) or e <= s:
                issue.add_warning("replace: invalid range at patch time; skipping")
                issue.status = "error"
                issue.error = "patch: invalid replace range"
                continue
            # Clamp to chapter bounds — a widened repeated_text span near the chunk end
            # can overrun the duration and break ffmpeg segmenting (the ch00_0022 crash).
            s = max(0.0, min(s, chapter_duration))
            e = max(0.0, min(e, chapter_duration))
            if e - s < 0.01:
                issue.add_warning("replace: range collapsed after clamping to chapter bounds; skipping")
                issue.status = "error"
                issue.error = "patch: replace range outside chapter"
                continue
            cuts.append((s, e, issue))

    # Sort by original-time start so we walk left to right
    cuts.sort(key=lambda x: (x[0], x[1]))

    # Detect overlap; flag (still patch, but warn).
    last_end = -1.0
    for s, e, issue in cuts:
        if s < last_end:
            issue.add_warning(
                f"overlaps a previous repair (this start={s:.2f} < prev end={last_end:.2f})"
            )
        last_end = max(last_end, e)

    # Build segment list
    parts: list[Path] = []
    events: list[AlignmentEvent] = []
    cursor = 0.0
    patched_cursor = 0.0
    seg_index = 0

    for s, e, issue in cuts:
        # Emit original [cursor, s) if non-empty
        if s > cursor:
            seg_path = work_dir / f"seg_orig_{seg_index:04d}.wav"
            _ffmpeg_segment(chapter_audio, cursor, s, seg_path, sample_rate, channels)
            parts.append(seg_path)
            patched_cursor += (s - cursor)
            seg_index += 1

        # Emit the repair clip. Guard the empty-path case: Path("") -> Path('.'), whose
        # .exists() is True, so the old code would ffprobe a DIRECTORY and crash the patch.
        repair_path = Path(issue.normalized_audio_path) if (issue.normalized_audio_path or "").strip() else None
        if repair_path is None or not repair_path.exists():
            if not (issue.repair_text or "").strip():
                # Blank-text "trim" (a repeated_text dedup) has no clip and CANNOT be
                # auto-applied safely: the flagged span covers BOTH copies of the line,
                # so deleting it would drop the line entirely. KEEP the original [s,e]
                # audio (no content lost), defer for a manual trim, and never crash.
                issue.add_warning("repeated_text/blank-text trim needs a manual edit — kept original audio")
                issue.status = "needs_review"
                issue.needs_human_listen = True
            else:
                issue.add_warning(f"normalized clip missing at patch time: {repair_path}")
                issue.status = "error"
                issue.error = "patch: normalized clip missing"
            # Keep the original [s, e] so no content is dropped; advance the cursor.
            seg_path = work_dir / f"seg_orig_{seg_index:04d}.wav"
            _ffmpeg_segment(chapter_audio, s, e, seg_path, sample_rate, channels)
            parts.append(seg_path)
            seg_index += 1
            patched_cursor += (e - s)
            cursor = e
            continue
        parts.append(repair_path)
        repair_dur = probe_audio(repair_path)["duration"]
        removed = e - s
        if (
            issue.patch_strategy == "replace"
            and removed > 0.05
            and not getattr(issue, "paragraph_coalesced", False)
            and repair_dur > MAX_REPLACE_DURATION_RATIO * removed
        ):
            # The regenerated clip dwarfs the span it would replace — the audit
            # span is almost certainly wrong. Don't apply it; keep the original
            # [s, e) audio and flag for review so we don't balloon the timeline.
            # (Skipped for paragraph-coalesced repairs: the clip is the whole
            # paragraph and is *meant* to overwrite the full region.)
            issue.add_warning(
                f"replace clip {repair_dur:.2f}s exceeds removed span {removed:.2f}s "
                f"by >{MAX_REPLACE_DURATION_RATIO:g}x; kept original audio for this region"
            )
            issue.status = "error"
            issue.error = "patch: replace span suspect (clip >> span); kept original"
            issue.needs_human_listen = True
            parts.pop()  # undo the repair clip appended above
            seg_path = work_dir / f"seg_orig_{seg_index:04d}.wav"
            _ffmpeg_segment(chapter_audio, s, e, seg_path, sample_rate, channels)
            parts.append(seg_path)
            seg_index += 1
            patched_cursor += removed
            cursor = e
            continue
        ev = AlignmentEvent(
            issue_id=issue.issue_id,
            strategy=issue.patch_strategy,
            original_start=s,
            original_end=e,
            inserted_duration=repair_dur,
            removed_duration=(e - s),
            patched_start=patched_cursor,
            patched_end=patched_cursor + repair_dur,
            crossfade_seconds=crossfade,
        )
        events.append(ev)
        patched_cursor += repair_dur
        cursor = e
        issue.status = "patched"

    # Trailing original segment
    if cursor < chapter_duration - 0.001:
        seg_path = work_dir / f"seg_orig_{seg_index:04d}.wav"
        _ffmpeg_segment(chapter_audio, cursor, chapter_duration, seg_path,
                        sample_rate, channels)
        parts.append(seg_path)

    if not parts:
        raise RuntimeError("No parts to concatenate — refusing to write empty patched audio")

    _ffmpeg_concat_with_crossfade(parts, patched_path, crossfade, sample_rate, channels)
    return events


def _patch_append(chapter_audio: Path, patched_path: Path,
                  issues: list[RepairIssue], work_dir: Path,
                  sample_rate: int, channels: int,
                  crossfade: float) -> list[AlignmentEvent]:
    parts = [chapter_audio]
    events: list[AlignmentEvent] = []
    chapter_duration = probe_audio(chapter_audio)["duration"]
    patched_cursor = chapter_duration
    for issue in issues:
        repair_path = Path(issue.normalized_audio_path)
        if not repair_path.exists():
            issue.status = "error"
            issue.error = "patch: normalized clip missing for append"
            continue
        repair_dur = probe_audio(repair_path)["duration"]
        parts.append(repair_path)
        events.append(AlignmentEvent(
            issue_id=issue.issue_id, strategy="append",
            inserted_duration=repair_dur,
            patched_start=patched_cursor,
            patched_end=patched_cursor + repair_dur,
            crossfade_seconds=crossfade,
        ))
        patched_cursor += repair_dur
        issue.status = "patched"
    _ffmpeg_concat_with_crossfade(parts, patched_path, crossfade, sample_rate, channels)
    return events


def _patch_prepend(chapter_audio: Path, patched_path: Path,
                   issues: list[RepairIssue], work_dir: Path,
                   sample_rate: int, channels: int,
                   crossfade: float) -> list[AlignmentEvent]:
    parts: list[Path] = []
    events: list[AlignmentEvent] = []
    patched_cursor = 0.0
    for issue in issues:
        repair_path = Path(issue.normalized_audio_path)
        if not repair_path.exists():
            issue.status = "error"
            issue.error = "patch: normalized clip missing for prepend"
            continue
        repair_dur = probe_audio(repair_path)["duration"]
        parts.append(repair_path)
        events.append(AlignmentEvent(
            issue_id=issue.issue_id, strategy="prepend",
            inserted_duration=repair_dur,
            patched_start=patched_cursor,
            patched_end=patched_cursor + repair_dur,
            crossfade_seconds=crossfade,
        ))
        patched_cursor += repair_dur
        issue.status = "patched"
    parts.append(chapter_audio)
    _ffmpeg_concat_with_crossfade(parts, patched_path, crossfade, sample_rate, channels)
    return events


def _patch_rebuild_from_chunks(
    chapter_audio: Path, patched_path: Path,
    issues: list[RepairIssue], work_dir: Path,
    sample_rate: int, channels: int,
    crossfade: float,
    chunk_manifest_path: Path,
) -> list[AlignmentEvent]:
    """Assemble the chapter from chunk files; swap defective chunks for repairs."""
    manifest = load_chunk_manifest(chunk_manifest_path)
    # Determine the chunk file list in order; require explicit per-chunk
    # audio path in the manifest.
    chunks_ordered: list[dict] = []
    if "chunks" in manifest:
        chunks_ordered = list(manifest["chunks"])
    elif "chapters" in manifest:
        for ch_id, ch in (manifest["chapters"].items() if isinstance(manifest["chapters"], dict)
                          else ((c.get("chapter_id", ""), c) for c in manifest["chapters"])):
            for c in ch.get("chunks", []):
                chunks_ordered.append(c)
    if not chunks_ordered:
        raise RuntimeError("rebuild_from_chunks: no chunks found in manifest")

    # Map chunk_id → repair clip
    repairs_by_chunk: dict[str, RepairIssue] = {}
    for issue in issues:
        if issue.target_chunk_id and issue.patch_strategy == "rebuild_from_chunks":
            repairs_by_chunk[issue.target_chunk_id] = issue

    parts: list[Path] = []
    events: list[AlignmentEvent] = []
    patched_cursor = 0.0
    for c in chunks_ordered:
        chunk_id = c.get("chunk_id") or c.get("id") or ""
        audio_path_str = c.get("audio_path") or c.get("audio_file") or ""
        if not audio_path_str:
            raise RuntimeError(f"rebuild_from_chunks: chunk {chunk_id} has no audio path in manifest")
        if chunk_id in repairs_by_chunk:
            issue = repairs_by_chunk[chunk_id]
            repair_path = Path(issue.normalized_audio_path)
            if not repair_path.exists():
                issue.status = "error"
                issue.error = "rebuild_from_chunks: normalized repair missing"
                # Fall back to the original chunk audio
                parts.append(Path(audio_path_str))
            else:
                repair_dur = probe_audio(repair_path)["duration"]
                parts.append(repair_path)
                events.append(AlignmentEvent(
                    issue_id=issue.issue_id, strategy="rebuild_from_chunks",
                    inserted_duration=repair_dur,
                    patched_start=patched_cursor,
                    patched_end=patched_cursor + repair_dur,
                    crossfade_seconds=crossfade,
                    note=f"replaced chunk {chunk_id}",
                ))
                patched_cursor += repair_dur
                issue.status = "patched"
                continue
        # Plain pass-through chunk
        parts.append(Path(audio_path_str))
        patched_cursor += probe_audio(Path(audio_path_str))["duration"]

    _ffmpeg_concat_with_crossfade(parts, patched_path, crossfade, sample_rate, channels)
    return events


def _patch_chapter_regenerate(
    chapter_audio: Path, patched_path: Path,
    issues: list[RepairIssue], work_dir: Path,
    sample_rate: int, channels: int,
    crossfade: float,
) -> list[AlignmentEvent]:
    """Concatenate the available repair clips in chapter order, ignoring original.

    Use when the user has supplied (via Speechify or manually) a fresh
    chapter-length audio as a `manual` decision. If there's only one big
    repair clip, that's the new chapter.
    """
    if not issues:
        raise RuntimeError("chapter_regenerate: no repair issues with audio")
    parts: list[Path] = []
    events: list[AlignmentEvent] = []
    patched_cursor = 0.0
    for issue in issues:
        repair_path = Path(issue.normalized_audio_path)
        if not repair_path.exists():
            issue.status = "error"
            issue.error = "chapter_regenerate: missing normalized clip"
            continue
        repair_dur = probe_audio(repair_path)["duration"]
        parts.append(repair_path)
        events.append(AlignmentEvent(
            issue_id=issue.issue_id, strategy="chapter_regenerate",
            inserted_duration=repair_dur,
            patched_start=patched_cursor,
            patched_end=patched_cursor + repair_dur,
            crossfade_seconds=crossfade,
        ))
        patched_cursor += repair_dur
        issue.status = "patched"
    _ffmpeg_concat_with_crossfade(parts, patched_path, crossfade, sample_rate, channels)
    return events


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def patch_chapter(
    chapter_audio: Path,
    issues: list[RepairIssue],
    layout: OutputLayout,
    chapter_id: str,
    crossfade: float = DEFAULT_CROSSFADE_SECONDS,
    chunk_manifest_path: Path | None = None,
) -> tuple[Path, AlignmentReport]:
    """Apply all patches for one chapter; return (patched_path, alignment)."""
    if not have_ffmpeg():
        raise RuntimeError("ffmpeg/ffprobe required for patching")
    if not chapter_audio.exists():
        raise FileNotFoundError(f"Chapter audio missing: {chapter_audio}")
    probe = probe_audio(chapter_audio)
    sample_rate = probe["sample_rate"] or 22050
    channels = probe["channels"] or 1

    layout.ensure()
    patched_path = layout.next_patched_version(chapter_id)
    work_dir = layout.patched_dir / f"_work_{patched_path.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Group by strategy. We honor a stable order: insert/replace first (these
    # actually mutate the chapter timeline); then append; then prepend; etc.
    by_strategy: dict[str, list[RepairIssue]] = {}
    for issue in issues:
        if issue.status not in {"normalized"}:
            continue
        by_strategy.setdefault(issue.patch_strategy or "insert", []).append(issue)

    # Special handling: rebuild_from_chunks and chapter_regenerate ignore the
    # original chapter timeline.
    if "rebuild_from_chunks" in by_strategy:
        if not chunk_manifest_path:
            raise RuntimeError("rebuild_from_chunks requires --manifest")
        events = _patch_rebuild_from_chunks(
            chapter_audio, patched_path, by_strategy["rebuild_from_chunks"],
            work_dir, sample_rate, channels, crossfade, chunk_manifest_path,
        )
    elif "chapter_regenerate" in by_strategy:
        events = _patch_chapter_regenerate(
            chapter_audio, patched_path, by_strategy["chapter_regenerate"],
            work_dir, sample_rate, channels, crossfade,
        )
    else:
        # Combine insert/replace into one timeline pass; then append, then prepend
        events: list[AlignmentEvent] = []
        ins_repl = by_strategy.get("insert", []) + by_strategy.get("replace", [])
        if ins_repl:
            events += _patch_insert_or_replace(
                chapter_audio, patched_path, ins_repl, work_dir,
                sample_rate, channels, crossfade,
            )
            # Subsequent append/prepend operate on the (now patched) file
            current_source = patched_path
        else:
            current_source = chapter_audio

        # If append present, fold it in by re-running over the in-progress file
        if "append" in by_strategy:
            next_path = layout.next_patched_version(chapter_id)
            evs = _patch_append(
                current_source, next_path, by_strategy["append"], work_dir,
                sample_rate, channels, crossfade,
            )
            events += evs
            patched_path = next_path
            current_source = next_path
        if "prepend" in by_strategy:
            next_path = layout.next_patched_version(chapter_id)
            evs = _patch_prepend(
                current_source, next_path, by_strategy["prepend"], work_dir,
                sample_rate, channels, crossfade,
            )
            events += evs
            patched_path = next_path

    final_probe = probe_audio(patched_path)
    report = AlignmentReport(
        original_audio=str(chapter_audio),
        patched_audio=str(patched_path),
        original_duration=probe["duration"],
        patched_duration=final_probe["duration"],
        events=events,
    )

    # Sidecar JSON next to the patched file
    sidecar = patched_path.with_suffix(".alignment.json")
    write_json(sidecar, {
        "original_audio": report.original_audio,
        "patched_audio": report.patched_audio,
        "original_duration": report.original_duration,
        "patched_duration": report.patched_duration,
        "generated_at": now_iso(),
        "events": [e.__dict__ for e in events],
    })

    # Clean up work dir of intermediate segments
    for f in work_dir.glob("seg_orig_*.wav"):
        try:
            f.unlink()
        except OSError:
            pass

    return patched_path, report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Patch a chapter audio file from a repair plan.")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--chapter-audio", type=Path, required=True)
    p.add_argument("--chapter-id", default=None)
    p.add_argument("--manifest", type=Path, default=None,
                   help="Chunk manifest (only needed for rebuild_from_chunks).")
    p.add_argument("--crossfade-seconds", type=float, default=DEFAULT_CROSSFADE_SECONDS)
    args = p.parse_args(argv)

    plan = read_json(args.plan)
    chapter_id = args.chapter_id or plan.get("chapter_id") or "chapter"
    issues = [RepairIssue(**i) for i in plan.get("issues", [])]
    layout = OutputLayout(args.out_dir)
    layout.ensure()

    patched_path, alignment = patch_chapter(
        args.chapter_audio, issues, layout, chapter_id,
        crossfade=args.crossfade_seconds,
        chunk_manifest_path=args.manifest,
    )
    plan["issues"] = [i.to_dict() for i in issues]
    plan["patched_audio_file"] = str(patched_path)
    plan["patch_step_completed_at"] = now_iso()
    write_json(args.plan, plan)
    info(f"Patched chapter written to {patched_path}")
    info(f"Alignment: {len(alignment.events)} event(s), "
         f"duration {alignment.original_duration:.2f}s → {alignment.patched_duration:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
