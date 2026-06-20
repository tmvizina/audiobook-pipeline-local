"""Auto-triage policy: audit-report finding → repair decision.

Lifted and extended from stage4_v2_driver.py's pick_decision. The "aggressive"
mode (default for this skill) also auto-acts on low_similarity and repeated_text
when there's enough evidence to place a patch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from _common import TriageDecision


# Minimum source-text length before we'll try to auto-regenerate a "missing_phrase".
# Short phrases are often cadence loss or punctuation drift, not actually missing
# audio. Matches audit_audiobook's --min-missing-phrase-chars default of 12.
MIN_PHRASE_CHARS = 12

# Minimum confidence to act on a "mangled_sentence" or "low_similarity" finding
# in aggressive mode. Below this we defer to a human.
AGGRESSIVE_MIN_CONFIDENCE = 0.50

# When the audit reports a zero-width range (end <= start), widen by this many
# seconds. Prevents replace strategies from inserting at a single point.
MIN_REPLACE_WIDTH_SECONDS = 1.5


def _safe_float(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _normalize_range(start, end) -> tuple[float | None, float | None]:
    s, e = _safe_float(start), _safe_float(end)
    if s is None or e is None:
        return s, e
    if e < s:
        s, e = e, s
    if e - s < 0.05:
        e = s + MIN_REPLACE_WIDTH_SECONDS
    return s, e


def triage_issue(
    issue: dict,
    chunk_id: str,
    *,
    aggressiveness: str = "aggressive",
) -> TriageDecision:
    """Classify one audit finding into a repair decision."""
    typ = (issue.get("type") or "").lower()
    src_text = (issue.get("source_text") or "").strip()
    confidence = _safe_float(issue.get("confidence")) or 0.0
    severity = (issue.get("severity") or "minor").lower()
    start = _safe_float(issue.get("estimated_start_seconds"))
    end = _safe_float(issue.get("estimated_end_seconds"))
    iid = issue.get("issue_id") or f"{chunk_id}_?"
    needs_human = bool(issue.get("needs_human_review"))
    # Placement hint from the audit (audiobook_audit.models.Issue):
    #   "none"         -> audit judged this a transcription artifact; do not repair
    #   "replace_span" -> regenerate the whole sentence, replace its measured span
    #   "insert"/""    -> legacy per-type default
    hint = (issue.get("repair_strategy_hint") or "").lower()

    base = dict(
        issue_id=iid,
        chunk_id=chunk_id,
        issue_type=typ,
        severity=severity,
        confidence=confidence,
    )

    strict = aggressiveness == "strict"
    span_ok = start is not None and end is not None and end > start

    def defer(note: str) -> TriageDecision:
        return TriageDecision(
            **base,
            decision="needs_review",
            patch_strategy="",
            repair_text="",
            notes=note,
        )

    # Tier-2 veto: if the failure-memory agent dissented — it judged this tier-1 flag a
    # false positive, e.g. a proper-noun/respelling mishear ("dahsee"->"Darcy") that is
    # actually present and correct — DEFER rather than auto-repair (which would waste a
    # render or double a present line). The dissent is surfaced for a human listen.
    if issue.get("tier2_dissent"):
        return defer(f"tier-2 dissent (suspected false positive): {str(issue.get('tier2_dissent'))[:90]}")

    def replace_span(note: str) -> TriageDecision:
        """Regenerate the whole sentence and replace its measured audio span.

        Safe to apply aggressively: replacing a span can't leave a doubled
        fragment, and the LLM judge vetoes pre-patch if the line is already
        present (so a false-positive flag re-renders harmlessly or is skipped).
        """
        s, e = _normalize_range(start, end)
        return TriageDecision(
            **base,
            decision="replace",
            patch_strategy="replace",
            repair_text=src_text,
            range_start=s,
            range_end=e,
            notes=note,
        )

    # STRICT mode: every flagged sentence that has both source text and a measured
    # audio span is patched via replace_span — UNLESS the type genuinely can't be
    # placed (extra_text needs delete-from-middle; timestamp_uncertain has no span).
    # This is the autonomous "patch all flagged" policy; the LLM judge + grading are
    # the autonomous safety net (pre-patch veto for already-present lines, post-patch
    # doubling/still-missing verdicts), and only judge-vetoed / grade-D-F items
    # escalate to a human.
    # repeated_text is excluded — it trims (replace-with-silence), not a sentence
    # re-render, so it keeps its dedicated logic below.
    if strict and src_text and span_ok and typ not in ("extra_text", "timestamp_uncertain", "repeated_text"):
        return replace_span("strict: replace-span flagged sentence (judge vetoes if already present)")

    # ------------------------------------------------------------------
    # Missing text — the safest auto-action
    # ------------------------------------------------------------------
    # trailing_truncation (tier-2): the final word/sentence is cut off. It carries
    # repair_strategy_hint="replace_span" — regenerate the final sentence and replace
    # its measured tail span (can't leave a doubled fragment), falling back to insert.
    if typ in ("missing_paragraph", "missing_sentence", "trailing_truncation"):
        if hint == "none":
            return defer(
                "audit flagged as transcription artifact (content words present) — "
                "not repairing (would duplicate the line)"
            )
        if not src_text:
            return defer("missing_* with empty source text — nothing to insert")
        if start is None:
            return defer("missing_* with no timestamp — cannot place insert")
        # Prefer whole-sentence replace over insert when the audit measured a
        # span and judged the line present-but-defective. Replacing the span
        # removes the bad audio first, so a slightly-off boundary can't leave a
        # doubled fragment the way a zero-width insert can.
        if hint == "replace_span" and end is not None and end > start:
            s, e = _normalize_range(start, end)
            return TriageDecision(
                **base,
                decision="replace",
                patch_strategy="replace",
                repair_text=src_text,
                range_start=s,
                range_end=e,
                notes="auto: replace whole-sentence span (present-but-defective)",
            )
        return TriageDecision(
            **base,
            decision="regenerate",
            patch_strategy="insert",
            repair_text=src_text,
            estimated_timestamp=start,
            notes="auto: missing text with source + timestamp",
        )

    if typ == "missing_phrase":
        if hint == "none":
            return defer("audit flagged missing_phrase as transcription artifact — not repairing")
        if not src_text or len(src_text) < MIN_PHRASE_CHARS:
            return defer(
                f"missing_phrase too short to auto-regen "
                f"({len(src_text)} chars < {MIN_PHRASE_CHARS}); often cadence loss"
            )
        if start is None:
            return defer("missing_phrase with no timestamp")
        return TriageDecision(
            **base,
            decision="regenerate",
            patch_strategy="insert",
            repair_text=src_text,
            estimated_timestamp=start,
            notes="auto: missing phrase with source + timestamp",
        )

    # ------------------------------------------------------------------
    # Mangled text — replace within a range
    # ------------------------------------------------------------------
    if typ == "mangled_sentence":
        if hint == "none":
            return defer("audit flagged mangled_sentence as function-word noise — not repairing")
        if not src_text or start is None or end is None:
            return defer("mangled_sentence missing source or timestamps for replace")
        if aggressiveness == "conservative" and confidence < AGGRESSIVE_MIN_CONFIDENCE:
            return defer(f"mangled_sentence conf {confidence:.2f} < {AGGRESSIVE_MIN_CONFIDENCE} (conservative mode)")
        s, e = _normalize_range(start, end)
        return TriageDecision(
            **base,
            decision="replace",
            patch_strategy="replace",
            repair_text=src_text,
            range_start=s,
            range_end=e,
            notes="auto: replace mangled audio range",
        )

    # ------------------------------------------------------------------
    # Aggressive-only auto-actions
    # ------------------------------------------------------------------
    if typ == "low_similarity":
        if aggressiveness not in ("aggressive", "strict"):
            return defer("low_similarity deferred in conservative mode")
        if not src_text:
            return defer("low_similarity with no source text — cannot regen")
        if start is None or end is None:
            return defer("low_similarity with incomplete range")
        if confidence < AGGRESSIVE_MIN_CONFIDENCE:
            return defer(f"low_similarity conf {confidence:.2f} < {AGGRESSIVE_MIN_CONFIDENCE}")
        if needs_human and severity == "minor":
            return defer("low_similarity flagged needs_human_review at minor severity — likely cadence")
        s, e = _normalize_range(start, end)
        return TriageDecision(
            **base,
            decision="replace",
            patch_strategy="replace",
            repair_text=src_text,
            range_start=s,
            range_end=e,
            notes="auto-aggressive: replace low_similarity range with source text",
        )

    if typ == "repeated_text":
        # repeated_text (audio doubling) is NOT safely auto-trimmable: the audit's
        # flagged span covers BOTH copies of the line, and which copy to cut isn't
        # determinable from the finding alone. A blank-text "replace with silence" can't
        # be synthesized (the generator rejects empty input) and deleting the whole span
        # would drop the line entirely — which previously crashed the patcher (ch00_0022).
        # So DEFER to a manual trim: surface it, never auto-act.
        return defer("repeated_text (audio doubling) — manual trim only; not auto-repairable "
                     "(the flagged span covers both copies of the line)")

    # ------------------------------------------------------------------
    # Always-defer types
    # ------------------------------------------------------------------
    if typ == "extra_text":
        return defer("extra_text would need delete-from-middle — not supported")

    if typ == "timestamp_uncertain":
        return defer("timestamp_uncertain alone — manual listen required")

    return defer(f"unsupported issue type for auto-decision: {typ}")


def triage_chunk_issues(
    issues: Iterable[dict],
    chunk_id: str,
    *,
    aggressiveness: str = "aggressive",
) -> list[TriageDecision]:
    """Apply triage to every issue from one chunk's audit row."""
    return [triage_issue(i, chunk_id, aggressiveness=aggressiveness) for i in issues]


# ---------------------------------------------------------------------------
# QA-report builder (consumed by audiobook-audio-repair-executor)
# ---------------------------------------------------------------------------

def build_qa_report_md(
    chunk_id: str,
    audio_path: Path,
    decisions: list[TriageDecision],
    raw_issues_by_id: dict[str, dict],
) -> str:
    """Render the markdown QA report the repair executor parses.

    Only actionable decisions are written. Returns "" if nothing is actionable.
    """
    actionable = [d for d in decisions if d.is_actionable()]
    if not actionable:
        return ""

    out: list[str] = []
    out.append(f"# Chapter ID: {chunk_id}\n")
    out.append("Auto-generated by audiobook-batch-pipeline auto_triage.\n")

    for d in actionable:
        raw = raw_issues_by_id.get(d.issue_id, {})
        out.append(f"## Issue {d.issue_id}\n")
        out.append(f"Target chunk id: {chunk_id}")
        out.append(f"Chunk file: {audio_path}")
        out.append(f"Type: {d.issue_type}")
        out.append(f"Severity: {d.severity}")
        out.append(f"Confidence: {d.confidence:.2f}")
        if raw.get("context_before"):
            out.append(f"Context before: {raw['context_before']}")
        if raw.get("context_after"):
            out.append(f"Context after: {raw['context_after']}")
        if d.repair_text:
            out.append("\n### Expected text")
            out.append(f"> {d.repair_text}\n")
        if raw.get("transcript_text"):
            out.append("### Observed transcript text")
            out.append(f"> {raw['transcript_text']}\n")
        out.append(f"Decision: {d.decision}")
        if d.patch_strategy:
            out.append(f"Patch strategy: {d.patch_strategy}")
        if d.repair_text and d.decision == "regenerate":
            out.append(f"Repair text: {d.repair_text}")
        if d.repair_text and d.decision == "replace":
            out.append(f"Repair text: {d.repair_text}")
        if d.estimated_timestamp is not None:
            out.append(f"Estimated timestamp: {d.estimated_timestamp:.2f}")
        if d.range_start is not None and d.range_end is not None:
            out.append(f"Range start: {d.range_start:.2f}")
            out.append(f"Range end: {d.range_end:.2f}")
        if d.notes:
            out.append(f"Notes: {d.notes}")
        out.append("\n---\n")

    return "\n".join(out)
