#!/usr/bin/env python3
"""
_common.py

Shared data structures, paths, and helpers used by every script in the
audiobook-audio-repair-executor skill.

The goal of this module is to keep the per-script files focused on their job
(parse / generate / normalize / patch / validate / grade) while standardizing on
a single in-memory representation of a repair issue. Any change to the issue
schema should happen here.

Conventions:
    - All paths are pathlib.Path
    - All times are float seconds, NaN if unknown
    - Decision strings are lower_snake_case
    - Status strings flow through a small finite vocabulary; see ISSUE_STATUSES
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# Decisions the user can write into the QA report; see SKILL.md for semantics.
DECISIONS = {
    "regenerate",
    "replace",
    "insert",
    "manual",
    "ignore",
    "needs_review",
    "chapter_regenerate",
}

# Patch strategies supported by patch_audio.py
PATCH_STRATEGIES = {
    "insert",
    "replace",
    "append",
    "prepend",
    "rebuild_from_chunks",
    "chapter_regenerate",
}

# Issue lifecycle states; flow is:
#   parsed -> planned -> generated -> normalized -> patched -> validated -> graded
# with terminals: ignored, needs_review, generation_rejected, error.
ISSUE_STATUSES = {
    "parsed",
    "planned",
    "queued_for_generation",
    "generated",
    "generation_rejected",
    "normalized",
    "patched",
    "patched_unvalidated",
    "validated",
    "graded",
    "ignored",
    "needs_review",
    "superseded",   # merged into a paragraph-level repair; skipped downstream
    "error",
}

GRADES = {"A", "B", "C", "D", "F", "Manual Review"}

# Issue types the QA report parser can recognize. Free-form types are fine —
# the executor only branches on the decision, not the type.
KNOWN_ISSUE_TYPES = {
    "missing_text",
    "skipped_chunk",
    "truncated_chunk",
    "partial_omission",
    "duplicated_audio",
    "out_of_order_audio",
    "hallucinated_wording",
    "severe_mismatch",
    "bad_pronunciation",
    "corrupted_audio",
    "silence_gap",
    "clipped_beginning",
    "clipped_ending",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RepairIssue:
    """One actionable finding from the QA report, plus the user's decision.

    Fields below are populated incrementally as the issue flows through the
    pipeline; everything optional starts None / NaN / [] and gets filled in.
    """
    # Identity / source ----------------------------------------------------
    issue_id: str
    chapter_id: str
    issue_type: str = "unknown"
    qa_report_path: str = ""

    # What the audio is supposed to say -----------------------------------
    expected_text: str = ""
    observed_text: str = ""
    missing_text: str = ""
    repair_text: str = ""     # overrides expected_text if set by user

    # Where in the audio --------------------------------------------------
    target_chunk_id: str = ""
    original_chunk_file: str = ""
    estimated_timestamp: float = float("nan")   # for insert / single-point
    range_start: float = float("nan")           # for replace
    range_end: float = float("nan")
    placement_confidence: str = "low"           # high | medium | low

    # User decision -------------------------------------------------------
    decision: str = "needs_review"   # see DECISIONS
    patch_strategy: str = ""         # see PATCH_STRATEGIES
    repair_audio_path: str = ""      # for manual decisions
    notes: str = ""

    # Set when this issue is a paragraph-level repair produced by
    # paragraph_coalesce.py (regenerate the whole enclosing paragraph and
    # overwrite its audio span). Lets the patcher skip the per-sentence
    # "clip >> span" rejection, since a paragraph clip is expected to span the
    # whole region rather than match a narrow removed sub-span.
    paragraph_coalesced: bool = False

    # Lifecycle / outputs -------------------------------------------------
    status: str = "parsed"
    raw_audio_path: str = ""
    normalized_audio_path: str = ""
    repair_duration_seconds: float = float("nan")

    # Post-validation grading --------------------------------------------
    post_repair_grade: str = ""
    restored_text_confidence: float = float("nan")
    placement_match_confidence: float = float("nan")
    transition_confidence: float = float("nan")
    needs_human_listen: bool = False

    # S1: span-level scoring — judge the repair by whether the *defective span*
    # crossed its own audit gate, not by the structurally-broken placement term.
    span_gate: float = float("nan")    # 0.82 paragraph / 0.78 sentence
    span_cleared: bool = False         # post-patch span similarity >= span_gate
    collateral_ok: bool = True         # no new doubling/regression introduced by the splice

    # LLM judge over Whisper evidence (llm_judge.py) ----------------------
    llm_verdict: str = ""             # clean_fix | doubled_word | doubled_sentence | ...
    llm_recommended_action: str = ""  # accept | rollback | redo_replace | skip_repair | human_listen
    llm_rationale: str = ""

    # Bookkeeping ---------------------------------------------------------
    retry_count: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str = ""

    # ---- convenience --------------------------------------------------
    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RepairPlan:
    """The single source of truth for what a repair run intends to do.

    Written to repair_plan.json before any audio is touched. In dry-run mode,
    this is the only output.
    """
    chapter_id: str
    source_text_file: str
    original_audio_file: str
    chunk_manifest_file: str
    qa_report_file: str
    patched_audio_file: str          # where the patched chapter will land
    out_dir: str
    generated_at: str
    issues: list[RepairIssue] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Replace any NaN float with None so JSON is valid
        return _replace_nan(d)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _replace_nan(obj: Any) -> Any:
    """Recursively replace NaN floats with None for JSON serialization."""
    if isinstance(obj, float):
        return None if obj != obj else obj  # NaN != NaN
    if isinstance(obj, dict):
        return {k: _replace_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_nan(v) for v in obj]
    return obj


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_replace_nan(data), indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Output layout helpers
# ---------------------------------------------------------------------------

@dataclass
class OutputLayout:
    """All output paths for a single chapter repair run, derived from out_dir."""
    out_dir: Path

    @property
    def text_dir(self) -> Path:        return self.out_dir / "text"
    @property
    def audio_raw_dir(self) -> Path:   return self.out_dir / "audio_raw"
    @property
    def audio_norm_dir(self) -> Path:  return self.out_dir / "audio_normalized"
    @property
    def patched_dir(self) -> Path:     return self.out_dir / "patched"
    @property
    def transcripts_dir(self) -> Path: return self.out_dir / "transcripts"
    @property
    def windows_dir(self) -> Path:     return self.transcripts_dir / "windows"
    @property
    def reports_dir(self) -> Path:     return self.out_dir / "reports"
    @property
    def logs_dir(self) -> Path:        return self.out_dir / "logs"

    def ensure(self) -> None:
        for d in (self.text_dir, self.audio_raw_dir, self.audio_norm_dir,
                  self.patched_dir, self.transcripts_dir, self.windows_dir,
                  self.reports_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def next_patched_version(self, chapter_id: str) -> Path:
        """Return the next unused patched output path (auto-increments v00N)."""
        i = 1
        while True:
            candidate = self.patched_dir / f"{chapter_id}_repaired_v{i:03d}.wav"
            if not candidate.exists():
                return candidate
            i += 1


# ---------------------------------------------------------------------------
# Text normalization for fuzzy comparisons
# ---------------------------------------------------------------------------

_CURLY = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...",
})
_PUNCT_STRIP = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def normalize_for_match(s: str) -> str:
    """Aggressive normalization for fuzzy text comparison only.

    Do not use this for the text that will actually be sent to TTS — only for
    "are these two strings approximately the same prose?" checks.
    """
    if not s:
        return ""
    s = s.translate(_CURLY).lower()
    s = _PUNCT_STRIP.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    return s


def light_normalize_for_tts(s: str) -> str:
    """Light normalization to use for prose that WILL be sent to TTS.

    Preserves punctuation and casing so narration cadence stays intact.
    """
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ---------------------------------------------------------------------------
# ffmpeg / ffprobe wrappers
# ---------------------------------------------------------------------------

def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def probe_audio(path: Path) -> dict:
    """Return basic audio info: duration, sample_rate, channels, codec."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels:format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")
    data = json.loads(result.stdout or "{}")
    streams = data.get("streams", [{}])
    fmt = data.get("format", {})
    s = streams[0] if streams else {}
    return {
        "duration": float(fmt.get("duration", 0.0) or 0.0),
        "sample_rate": int(s.get("sample_rate", 0) or 0),
        "channels": int(s.get("channels", 0) or 0),
        "codec": s.get("codec_name", "?"),
    }


def measure_loudness_dbfs(path: Path) -> tuple[float, float]:
    """Return (mean_dBFS, max_dBFS) using ffmpeg volumedetect.

    Returns (-inf, -inf) when the file is empty / silent.
    """
    cmd = [
        "ffmpeg", "-nostats", "-hide_banner",
        "-i", str(path),
        "-af", "volumedetect",
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    err_text = result.stderr or ""
    mean = -float("inf")
    peak = -float("inf")
    for line in err_text.splitlines():
        if "mean_volume" in line:
            try:
                mean = float(line.split(":")[1].split("dB")[0].strip())
            except (ValueError, IndexError):
                pass
        elif "max_volume" in line:
            try:
                peak = float(line.split(":")[1].split("dB")[0].strip())
            except (ValueError, IndexError):
                pass
    return mean, peak


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def info(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"WARN: {msg}", file=sys.stderr, flush=True)


def err(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def load_chunk_manifest(path: Path) -> dict:
    """Load the chunk manifest produced by audiobook-text-prep-chunker.

    Tolerates both per-chapter and combined-batch manifest shapes.
    """
    data = read_json(path)
    # Heuristic: if top-level has "chapters", it's a batch manifest. If it has
    # "chunks", it's a single-chapter manifest. Pass through unchanged.
    return data


def find_chunk_in_manifest(manifest: dict, chunk_id: str) -> dict | None:
    """Return the chunk record for chunk_id, or None.

    Walks both shapes (top-level chunks list, or chapters.*.chunks).
    """
    def _walk(chunks: Iterable[dict]) -> dict | None:
        for c in chunks:
            if c.get("chunk_id") == chunk_id or c.get("id") == chunk_id:
                return c
        return None

    if "chunks" in manifest:
        hit = _walk(manifest["chunks"])
        if hit:
            return hit
    if "chapters" in manifest:
        chapters = manifest["chapters"]
        if isinstance(chapters, dict):
            chapters = chapters.values()
        for ch in chapters:
            hit = _walk(ch.get("chunks", []))
            if hit:
                return hit
    return None
