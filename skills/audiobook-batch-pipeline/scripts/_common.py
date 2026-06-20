"""Shared types and path helpers for the audiobook batch pipeline."""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# -- Paths inside <prep_root> ------------------------------------------------

class PrepLayout:
    """Conventions for the prep-output directory layout."""

    def __init__(self, prep_root: Path):
        self.prep_root = prep_root.resolve()
        self.manifest_path = self.prep_root / "chunk_manifest.json"
        self.chunks_source_dir = self.prep_root / "chunks"
        self.batches_dir = self.prep_root / "batches"
        self.speechify_config = self.prep_root / "speechify_config.json"

    def chapter_audio_dir(self, chapter_id: str) -> Path:
        """Per-chapter generated-audio dir: <prep_root>/_gen/<chapter_id>/.
        The single audio layout the chunker, the generator
        (model_test_generate --out-dir _gen) and the repair-executor all use.
        Replaces the old flat <prep_root>/audio/chunks/ dir."""
        return self.prep_root / "_gen" / chapter_id

    def audio_path(self, chunk_id: str) -> Path:
        """Resolve one chunk's mp3 under its chapter's _gen dir. chunk_id is
        <chapter>_<NNNN>; the chapter may itself contain '_' (e.g. ch00_5)."""
        return self.chapter_audio_dir(chunk_id.rsplit("_", 1)[0]) / f"{chunk_id}.mp3"

    def batch_dir(self, batch_id: str) -> Path:
        return self.batches_dir / batch_id

    def chapter_dir(self, batch_id: str, chapter_id: str) -> Path:
        return self.batch_dir(batch_id) / chapter_id

    def audit_pass_dir(self, batch_id: str, chapter_id: str, pass_idx: int) -> Path:
        return self.chapter_dir(batch_id, chapter_id) / f"audit_pass{pass_idx}"

    def repairs_pass_dir(self, batch_id: str, chapter_id: str, pass_idx: int) -> Path:
        return self.chapter_dir(batch_id, chapter_id) / f"repairs_pass{pass_idx}"

    def staging_dir(self, batch_id: str, chapter_id: str, pass_idx: int) -> Path:
        return self.chapter_dir(batch_id, chapter_id) / "staging" / f"pass{pass_idx}"

    def final_dir(self, batch_id: str, chapter_id: str) -> Path:
        return self.chapter_dir(batch_id, chapter_id) / "final"


# -- Issue + decision data classes -------------------------------------------

@dataclass
class TriageDecision:
    """Result of auto-triaging one audit finding."""
    issue_id: str
    chunk_id: str
    issue_type: str
    severity: str
    confidence: float
    decision: str           # regenerate | replace | manual | ignore | needs_review
    patch_strategy: str     # insert | replace | append | prepend | ""
    repair_text: str        # the prose to send to TTS, or "" if not applicable
    range_start: Optional[float] = None
    range_end: Optional[float] = None
    estimated_timestamp: Optional[float] = None
    notes: str = ""

    def is_actionable(self) -> bool:
        return self.decision in ("regenerate", "replace", "manual")


# -- Per-pass + per-chapter + batch state ------------------------------------

@dataclass
class IssueCounts:
    critical: int = 0
    major: int = 0
    minor: int = 0
    total: int = 0


@dataclass
class PassResult:
    pass_idx: int
    audit_counts: IssueCounts = field(default_factory=IssueCounts)
    actionable_decisions: int = 0
    deferred_decisions: int = 0
    repairs_attempted: int = 0
    repairs_succeeded: int = 0
    repair_grades: dict = field(default_factory=dict)   # grade -> count
    error: Optional[str] = None


@dataclass
class ChapterResult:
    chapter_id: str
    batch_id: str
    started_at: str
    ended_at: str = ""
    elapsed_seconds: float = 0.0
    chunk_count: int = 0
    chunks_generated: int = 0
    chunks_generation_failed: int = 0
    passes: list[PassResult] = field(default_factory=list)
    final_audit: Optional[IssueCounts] = None
    chunks_patched: int = 0
    deferred_issues: list[dict] = field(default_factory=list)
    final_mp3_path: str = ""
    duration_seconds: float = 0.0
    status: str = "in_progress"   # in_progress | good | needs_review | failed | skipped | awaiting_inspection
    failure_reason: Optional[str] = None
    gate_dir: str = ""            # set when status == awaiting_inspection: where the deterministic repair plan lives


@dataclass
class BatchResult:
    batch_id: str
    started_at: str
    ended_at: str = ""
    elapsed_seconds: float = 0.0
    chapter_ids: list[str] = field(default_factory=list)
    chapters: list[ChapterResult] = field(default_factory=list)


# -- IO helpers --------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_batch_id(chapter_ids: list[str]) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not chapter_ids:
        return stamp
    first, last = chapter_ids[0], chapter_ids[-1]
    if first == last:
        return f"{stamp}_{first}"
    return f"{stamp}_{first}-{last}"


def atomic_write_json(path: Path, data, *, retries: int = 12, backoff: float = 0.25) -> None:
    """Atomically write JSON, resilient to the Windows shared-file race.

    The pipelined orchestrator writes the manifest from generation workers while
    repair subprocesses read it. On Windows `os.replace` over an *open* target
    raises PermissionError (WinError 5/32); POSIX rename does not. So we use a
    per-process temp file (no two writers share one) and retry the swap across the
    brief reader-lock window, falling back to a direct in-place write so progress
    is never lost.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(data, "__dataclass_fields__"):
        payload = asdict(data)
    else:
        payload = data
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:  # target momentarily open by a reader
            last_err = e
            time.sleep(backoff * (attempt + 1))
    # Atomic swap kept losing the race — write in place so we don't drop progress.
    try:
        path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)
        return
    except Exception:
        tmp.unlink(missing_ok=True)
        raise last_err if last_err else RuntimeError("atomic_write_json failed")


async def atomic_write_json_async(path: Path, data, *, retries: int = 12,
                                  backoff: float = 0.25) -> None:
    """Async-safe variant of :func:`atomic_write_json` for the event loop.

    The serialization (``json.dumps``) and temp-file write run synchronously, so
    they are atomic with respect to other coroutines mutating ``data`` — there is
    no ``await`` between snapshotting and writing. Only the Windows lock-race
    retry waits use ``await asyncio.sleep`` instead of a blocking ``time.sleep``,
    so a contended swap no longer freezes every other worker on the loop.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(data) if hasattr(data, "__dataclass_fields__") else data
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:  # target momentarily open by a reader
            last_err = e
            await asyncio.sleep(backoff * (attempt + 1))
    try:
        path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)
        return
    except Exception:
        tmp.unlink(missing_ok=True)
        raise last_err if last_err else RuntimeError("atomic_write_json_async failed")


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def chunks_for_chapter(manifest: dict, chapter_id: str) -> list[dict]:
    """Return the manifest chunks belonging to one source_file_id (a.k.a. chapter)."""
    out = []
    for c in manifest.get("chunks", []):
        if c.get("source_file_id") == chapter_id:
            out.append(c)
    out.sort(key=lambda c: int(c.get("sequence_in_source") or 0))
    return out


def all_chapter_ids(manifest: dict) -> list[str]:
    """Return chapter IDs in manifest order, deduplicated."""
    seen, out = set(), []
    for c in manifest.get("chunks", []):
        sid = c.get("source_file_id")
        if sid and sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def completed_chapters(layout: PrepLayout) -> set[str]:
    """Scan batches/ for chapters that already have a final/<chapter>.mp3."""
    done: set[str] = set()
    if not layout.batches_dir.exists():
        return done
    for batch in layout.batches_dir.iterdir():
        if not batch.is_dir():
            continue
        for ch in batch.iterdir():
            if not ch.is_dir():
                continue
            final = ch / "final" / f"{ch.name}.mp3"
            if final.exists():
                done.add(ch.name)
    return done


def pick_chapters(
    manifest: dict,
    layout: PrepLayout,
    *,
    explicit: Optional[list[str]] = None,
    batch_size: int = 5,
    start_after: Optional[str] = None,
) -> list[str]:
    """Resolve which chapters to process this batch."""
    all_ids = all_chapter_ids(manifest)
    if explicit:
        # Validate they exist in the manifest
        bad = [c for c in explicit if c not in all_ids]
        if bad:
            raise SystemExit(f"Unknown chapter(s) not in manifest: {bad}")
        return explicit

    done = completed_chapters(layout)
    candidates = [c for c in all_ids if c not in done]
    if start_after:
        if start_after in all_ids:
            cutoff = all_ids.index(start_after) + 1
            candidates = [c for c in all_ids[cutoff:] if c not in done]
        else:
            raise SystemExit(f"--start-after chapter not in manifest: {start_after}")
    return candidates[:batch_size]
