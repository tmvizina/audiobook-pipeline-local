"""Pydantic models for the audit report.

Mirrors the JSON schema in the README. We keep `extra="forbid"` off so the
report stays forward-compatible when later passes add fields.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

IssueType = Literal[
    "missing_sentence",
    "missing_phrase",
    "missing_paragraph",
    "repeated_text",
    "mangled_sentence",
    "extra_text",
    "low_similarity",
    "timestamp_uncertain",
    # Promoted from a tier-2 mismatch report: the final word/sentence of a chunk is
    # cut off (audio ends before the source does). No tier-1 detector emits it yet;
    # the tier-2 failure-memory agent raises it. New types are added HERE by a human
    # after the end-of-run mismatch report flags them — never mutated at runtime.
    "trailing_truncation",
]
Severity = Literal["critical", "major", "minor"]
ChunkStatus = Literal["passed", "flagged", "failed"]
# "speechmark_exact" (S6): bounds read directly from a Speechify speechmark word
# object's start_time/end_time — a generation-time *address*, deterministic and
# Whisper-independent. Distinct from "exact" (a Whisper word-window slide).
TimestampConfidence = Literal[
    "exact", "approximate", "insertion_point", "unknown", "speechmark_exact"
]
RecommendedAction = Literal[
    "regenerate_clip",
    "manually_listen",
    "ignore_low_risk",
    "inspect_boundary",
]
# How a downstream repair should place the fix for this issue:
#   ""            — unset; triage uses the per-type default (missing→insert,
#                   mangled→replace). Keeps old reports forward-compatible.
#   "replace_span"— regenerate the whole sentence and REPLACE its measured audio
#                   span (estimated_start/end). Preferred for present-but-garbled
#                   text — replacing the span can't leave a doubled fragment.
#   "insert"      — splice a fresh clip in without removing audio. Only correct
#                   when the text is genuinely absent.
#   "none"        — do not repair. Set when the audit judges the finding a
#                   transcription artifact (e.g. Whisper dropped a function word
#                   but every content word is actually present).
RepairStrategyHint = Literal["", "replace_span", "insert", "none"]


class Issue(BaseModel):
    issue_id: str
    type: IssueType
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    needs_repair: bool = False
    needs_human_review: bool = False
    source_text: str = ""
    transcript_text: str = ""
    context_before: str = ""
    context_after: str = ""
    estimated_start_seconds: float = 0.0
    estimated_end_seconds: float = 0.0
    timestamp_confidence: TimestampConfidence = "unknown"
    recommended_action: RecommendedAction = "manually_listen"
    repair_strategy_hint: RepairStrategyHint = ""
    notes: str = ""
    # --- S6 (speechmark-anchored): all optional, forward/backward compatible ---
    # Provenance of estimated_start/end: "speechmark" (exact, deterministic) vs
    # "whisper_neighbor" (the legacy _neighbor_bounds estimate). None on old reports.
    anchor_source: Optional[str] = None
    # Engine-input presence cross-tab (source.txt vs speechmark.value vs Whisper).
    # CANDIDATES requiring confirmation — see strategy-6: present_in_value=False is
    # a prep_drop candidate (confirm vs manifest), present_in_value=True &
    # present_in_whisper=False is a synth_drop candidate (confirm vs Whisper).
    present_in_value: Optional[bool] = None
    present_in_whisper: Optional[bool] = None
    input_presence_verdict: Optional[str] = None  # prep_drop | synth_drop | present_in_both
    # --- S1 (span-level scoring): the flag's OWN similarity, not the chunk mean. ---
    # Set only when the issue has a precise window (speechmark_exact or Whisper exact),
    # so "did THIS sentence cross 0.78/0.82?" is readable per flag. None when unscored.
    span_similarity: Optional[float] = None
    span_gate: Optional[float] = None       # 0.78 sentence / 0.82 paragraph
    span_cleared: Optional[bool] = None     # span_similarity >= span_gate
    # --- Tier-2 (failure-memory agent): all optional, additive, forward/backward
    # compatible. None on every tier-1 flag. "tier1" never appears here — a flag with
    # source_tier == "tier2" was raised by the bounded investigative agent (behind the
    # --tier2 flag), and memory_type_id is the failure-memory type it matched. Tier-2
    # flags flow through the SAME report; the merge never lowers a tier-1 flag.
    source_tier: Optional[str] = None       # None (tier-1) | "tier2"
    memory_type_id: Optional[str] = None    # failure-memory type_id the agent matched
    tier2_dissent: Optional[str] = None     # set when tier-2 thinks a tier-1 flag is a false positive


class ChunkReport(BaseModel):
    chunk_id: str
    source_file: str
    audio_file: str
    duration_seconds: float = 0.0
    status: ChunkStatus = "passed"
    overall_similarity: float = 0.0
    issues: List[Issue] = Field(default_factory=list)
    # Free-form bag for debugging; not part of the schema we promise downstream.
    error: Optional[str] = None


class ReportSettings(BaseModel):
    whisper_model: str
    device: str
    language: Optional[str] = None
    second_whisper_pass: bool = False
    compute_type: str = "auto"
    sentence_similarity_threshold: float = 0.78
    paragraph_similarity_threshold: float = 0.82
    mangled_low_band: float = 0.45
    mangled_high_band: float = 0.78
    repair_confidence_threshold: float = 0.75
    min_missing_phrase_chars: int = 12


class ReportSummary(BaseModel):
    chunks_total: int = 0
    chunks_passed: int = 0
    chunks_flagged: int = 0
    chunks_failed: int = 0
    critical_issues: int = 0
    major_issues: int = 0
    minor_issues: int = 0
    needs_repair_count: int = 0
    needs_human_review_count: int = 0
    # S4: instrument-trust guard. The severity totals above are summed
    # per-issue across chunks; `severity_granularity` declares that so any
    # downstream consumer counts the same way, and `reconciled` is the
    # self-check that the totals equal an independent per-chunk reccount.
    severity_granularity: str = "per_issue"
    reconciled: bool = True


class AudiobookReport(BaseModel):
    project: str = "audiobook_audit"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    settings: ReportSettings
    summary: ReportSummary = Field(default_factory=ReportSummary)
    chunks: List[ChunkReport] = Field(default_factory=list)


# Internal (non-serialized) helpers — kept here so transcribe/align share shape.

class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: Optional[float] = None


class TranscriptSegment(BaseModel):
    """One Whisper segment plus its normalized form (filled later)."""
    index: int
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = Field(default_factory=list)
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None


class Transcript(BaseModel):
    chunk_id: str
    language: Optional[str]
    duration: float
    text: str
    segments: List[TranscriptSegment] = Field(default_factory=list)
    model: str
    compute_type: str
    beam_size: int
    temperature: float
