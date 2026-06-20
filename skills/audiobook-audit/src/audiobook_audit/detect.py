"""Pass 3: convert alignment evidence into Issues + consensus checks.

INVARIANT — repairs are always whole-sentence, never single words/fragments.
The detection unit is the sentence: every Issue's `source_text` is the full
enclosing sentence (`unit.text`, where `unit = a.source` is a sentence from the
alignment), and `mangled_sentence` carries `repair_strategy_hint="replace_span"`
so a garbled word causes the WHOLE sentence to be regenerated and its measured
audio span replaced — not a sub-sentence splice. `missing_phrase` here means a
short *sentence* (e.g. "Yes."), not a fragment. Do not introduce sub-sentence
ranges; keep the patch unit at the sentence so spliced audio never starts or
ends mid-sentence.

Detection logic:
  - missing_sentence / missing_paragraph: alignment marked is_missing AND the
    paragraph-level consensus also fails for that paragraph.
  - mangled_sentence: similarity in the mid-band (low_band..high_band).
  - repeated_text: a single source sentence wins two distinct, non-adjacent
    transcript segments above a strong threshold; or two consecutive
    transcript segments have very high similarity to each other.
  - extra_text / hallucinated: transcript segments with zero `usage` and a low
    similarity to every source sentence — likely Whisper hallucination.
  - low_similarity: whole-chunk fallback when overall_similarity is low and no
    other rule fired (so the chunk still gets a needs_human_review flag).

Confidence scoring:
  - base score per rule
  - +0.15 if consensus pass (paragraph-level) agrees
  - +0.10 if second Whisper pass (when present) also flagged something nearby
  - clamped to [0,1]
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from .align import AlignmentResult, SentenceAlignment, align_paragraphs
from .models import (
    Issue,
    RecommendedAction,
    Severity,
)
from .models import Transcript
from .normalize import SourceUnit, normalize_for_compare
from .utils import clamp, is_proper_noun_only_diff


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _id(chunk_id: str, n: int) -> str:
    return f"{chunk_id}_{n:03d}"


def _downgrade(sev: Severity) -> Severity:
    return {"critical": "major", "major": "minor", "minor": "minor"}[sev]


def _neighbor_bounds(
    idx: int,
    alignments: List[SentenceAlignment],
    transcript: Transcript,
) -> Tuple[float, float, str]:
    """Estimate timestamps for a *missing* sentence using neighbors.

    Returns (start, end, timestamp_confidence_str)."""
    # Walk left for previous matched neighbor.
    prev_end: Optional[float] = None
    for j in range(idx - 1, -1, -1):
        a = alignments[j]
        if a.best_segment_index is not None and a.best_segment_similarity >= 0.6:
            prev_end = transcript.segments[a.best_segment_index].end
            break
    # Walk right for next matched neighbor.
    next_start: Optional[float] = None
    for j in range(idx + 1, len(alignments)):
        a = alignments[j]
        if a.best_segment_index is not None and a.best_segment_similarity >= 0.6:
            next_start = transcript.segments[a.best_segment_index].start
            break

    if prev_end is not None and next_start is not None:
        return prev_end, next_start, "insertion_point"
    if prev_end is not None:
        return prev_end, max(prev_end, transcript.duration), "approximate"
    if next_start is not None:
        return 0.0, next_start, "approximate"
    return 0.0, transcript.duration, "unknown"


def _context(idx: int, alignments: List[SentenceAlignment]) -> Tuple[str, str]:
    before = alignments[idx - 1].source.text if idx - 1 >= 0 else ""
    after = alignments[idx + 1].source.text if idx + 1 < len(alignments) else ""
    return before, after


def _consensus_para_score(
    para_idx: int,
    para_alignment: List[Tuple[int, float, str]],
) -> float:
    for p, score, _ in para_alignment:
        if p == para_idx:
            return score
    return 0.0


def _recommended(sev: Severity, needs_repair: bool) -> RecommendedAction:
    if needs_repair and sev in ("critical", "major"):
        return "regenerate_clip"
    if sev == "critical":
        return "regenerate_clip"
    if sev == "major":
        return "manually_listen"
    return "inspect_boundary"


def _content_recall_vs_transcript(text: str, transcript_text: str, compiled_reverse) -> float:
    """Fraction of a unit's content words (len>=3) present anywhere in the transcript
    token set. HIGH => the words ARE spoken (Whisper just failed to align a short or
    standalone unit), so flagging it 'missing' would make a repair INSERT an
    already-spoken line and DOUBLE it. Returns 1.0 when there are no content words."""
    src = normalize_for_compare(text, compiled_reverse).split()
    tx = set(normalize_for_compare(transcript_text).split())
    content = [t for t in src if len(t) >= 3] or src
    if not content:
        return 1.0
    return sum(1 for t in content if t in tx) / len(content)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def detect_issues(
    chunk_id: str,
    source_units: List[SourceUnit],
    transcript: Transcript,
    alignment: AlignmentResult,
    *,
    second_transcript: Optional[Transcript] = None,
    sentence_threshold: float = 0.78,
    paragraph_threshold: float = 0.82,
    mangled_low: float = 0.45,
    mangled_high: float = 0.78,
    min_missing_phrase_chars: int = 12,
    repair_confidence_threshold: float = 0.75,
    compiled_reverse=None,
) -> List[Issue]:
    issues: List[Issue] = []
    counter = 0

    para_align = align_paragraphs(
        source_units, transcript, paragraph_threshold=paragraph_threshold
    )
    para_scores: Dict[int, float] = {p: s for p, s, _ in para_align}

    # --- Build second-pass quick lookup (whole-text similarity proxy) ---
    second_overall_sim: Optional[float] = None
    if second_transcript is not None:
        src_concat = normalize_for_compare(" ".join(u.text for u in source_units), compiled_reverse)
        tx2 = normalize_for_compare(second_transcript.text)
        if src_concat and tx2:
            second_overall_sim = fuzz.token_set_ratio(src_concat, tx2) / 100.0

    # ---- Missing paragraphs first (so we don't double-report constituent sentences) ----
    flagged_paras: set[int] = set()
    para_units: Dict[int, List[SourceUnit]] = {}
    for u in source_units:
        para_units.setdefault(u.para_index, []).append(u)

    for p_idx, units in sorted(para_units.items()):
        sim = para_scores.get(p_idx, 0.0)
        if sim >= paragraph_threshold:
            continue
        # Heuristic: paragraph is "missing" only if *most* of its sentences are
        # missing in the sentence pass too.
        sent_aligns = [a for a in alignment.sentence_alignments if a.source.para_index == p_idx]
        if not sent_aligns:
            continue
        missing_share = sum(1 for a in sent_aligns if a.is_missing) / len(sent_aligns)
        if missing_share < 0.6 and sim > 0.5:
            continue

        # Short-paragraph guard (the paragraph-level mirror of min_missing_phrase_chars).
        # A tiny standalone paragraph — a one-line dialogue beat like "Yes." or "Gods.
        # Which boat?" — cannot be reliably localized, so align_paragraphs can mark it
        # missing even when it WAS spoken. Auto-inserting it then DOUBLES the line.
        para_text = units[0].para_text
        para_norm = normalize_for_compare(para_text, compiled_reverse)
        is_short = len(para_norm.split()) <= 3 or len(para_norm) < min_missing_phrase_chars
        if is_short:
            recall = _content_recall_vs_transcript(para_text, transcript.text, compiled_reverse)
            if recall >= 0.5:
                # Content words are present in the transcript -> Whisper alignment
                # artifact, not a real drop. Skip (auto-insert would double it).
                continue
            # Genuinely short-and-absent: too short to auto-repair safely -> surface
            # for a human listen rather than auto-inserting (which risks doubling).
            counter += 1
            si = alignment.sentence_alignments.index(sent_aligns[0])
            s0, e0, tsc = _neighbor_bounds(si, alignment.sentence_alignments, transcript)
            b0, a0 = _context(si, alignment.sentence_alignments)
            issues.append(
                Issue(
                    issue_id=_id(chunk_id, counter),
                    type="missing_paragraph",
                    severity="minor",
                    confidence=0.4,
                    needs_repair=False,
                    needs_human_review=True,
                    source_text=para_text,
                    transcript_text="",
                    context_before=b0,
                    context_after=a0,
                    estimated_start_seconds=s0,
                    estimated_end_seconds=e0,
                    timestamp_confidence=tsc,  # type: ignore[arg-type]
                    recommended_action="manually_listen",
                    repair_strategy_hint="none",
                    notes=(
                        f"Short standalone paragraph flagged missing (content recall "
                        f"{recall:.2f}) but too short to localize/auto-repair — surface for a "
                        f"human; auto-insert could double an already-spoken line."
                    ),
                )
            )
            flagged_paras.add(p_idx)
            continue

        # Estimate timestamps from neighbors of the first/last sentence of paragraph.
        first_idx = alignment.sentence_alignments.index(sent_aligns[0])
        last_idx = alignment.sentence_alignments.index(sent_aligns[-1])
        start, _, ts_conf_start = _neighbor_bounds(first_idx, alignment.sentence_alignments, transcript)
        _, end, ts_conf_end = _neighbor_bounds(last_idx, alignment.sentence_alignments, transcript)
        ts_conf = "insertion_point" if ts_conf_start == ts_conf_end == "insertion_point" else "approximate"
        if start == 0.0 and end >= transcript.duration:
            ts_conf = "unknown"

        # Confidence: low paragraph sim + many missing sentences → strong signal.
        conf = clamp(0.55 + (1.0 - sim) * 0.4 + missing_share * 0.2, 0.0, 1.0)
        if second_overall_sim is not None and second_overall_sim < paragraph_threshold:
            conf = clamp(conf + 0.1, 0.0, 1.0)

        sev: Severity = "critical"
        needs_repair = conf >= repair_confidence_threshold

        before, after = _context(first_idx, alignment.sentence_alignments)
        para_text = units[0].para_text

        counter += 1
        issues.append(
            Issue(
                issue_id=_id(chunk_id, counter),
                type="missing_paragraph",
                severity=sev,
                confidence=conf,
                needs_repair=needs_repair,
                needs_human_review=not needs_repair,
                source_text=para_text,
                transcript_text="",
                context_before=before,
                context_after=after,
                estimated_start_seconds=start,
                estimated_end_seconds=end,
                timestamp_confidence=ts_conf,  # type: ignore[arg-type]
                recommended_action=_recommended(sev, needs_repair),
                notes=(
                    f"Paragraph similarity {sim:.2f} below threshold {paragraph_threshold:.2f}; "
                    f"{int(missing_share*100)}% of its sentences also failed sentence-level matching."
                ),
            )
        )
        flagged_paras.add(p_idx)

    # ---- Per-sentence issues ----
    for i, a in enumerate(alignment.sentence_alignments):
        unit = a.source
        if unit.para_index in flagged_paras:
            continue
        if not unit.norm:
            continue

        sim = max(a.best_segment_similarity, a.best_window_similarity)

        # Missing sentence
        if a.is_missing:
            # Guard against the #1 duplication source. A low Whisper similarity
            # is often a transcription artifact, not absent audio: a dropped
            # function word ("of"/"to"/"a"), a re-segmentation, or a minor
            # mis-hear. If every *content* word is actually present in the
            # transcript, inserting a regenerated clip here would play the line
            # TWICE. Surface for a human at most; never auto-repair.
            if a.word_diff_kind == "only_function_words" or a.content_word_recall >= 0.85:
                counter += 1
                start, end, ts_conf = _neighbor_bounds(i, alignment.sentence_alignments, transcript)
                before, after = _context(i, alignment.sentence_alignments)
                issues.append(
                    Issue(
                        issue_id=_id(chunk_id, counter),
                        type="missing_sentence",
                        severity="minor",
                        confidence=0.3,
                        needs_repair=False,
                        needs_human_review=True,
                        source_text=unit.text,
                        transcript_text=a.best_window_text,
                        context_before=before,
                        context_after=after,
                        estimated_start_seconds=start,
                        estimated_end_seconds=end,
                        timestamp_confidence=ts_conf,  # type: ignore[arg-type]
                        recommended_action="manually_listen",
                        repair_strategy_hint="none",
                        notes=(
                            f"Low similarity but content words present "
                            f"(recall {a.content_word_recall:.2f}, diff '{a.word_diff_kind}') — "
                            f"likely a Whisper artifact (dropped function word / re-segmentation), "
                            f"not missing audio. Not auto-repaired to avoid duplicating the line."
                        ),
                    )
                )
                continue

            if len(unit.text) < min_missing_phrase_chars:
                # Probably "Yes." / "He nodded." — TTS may have collapsed it.
                # Surface as minor + needs_human_review, never auto-repair.
                counter += 1
                start, end, ts_conf = _neighbor_bounds(i, alignment.sentence_alignments, transcript)
                issues.append(
                    Issue(
                        issue_id=_id(chunk_id, counter),
                        type="missing_phrase",
                        severity="minor",
                        confidence=0.4,
                        needs_repair=False,
                        needs_human_review=True,
                        source_text=unit.text,
                        transcript_text=a.best_window_text,
                        context_before=alignment.sentence_alignments[i - 1].source.text if i > 0 else "",
                        context_after=alignment.sentence_alignments[i + 1].source.text if i + 1 < len(alignment.sentence_alignments) else "",
                        estimated_start_seconds=start,
                        estimated_end_seconds=end,
                        timestamp_confidence=ts_conf,  # type: ignore[arg-type]
                        recommended_action="manually_listen",
                        notes="Short sentence with low similarity — could be cadence loss, not necessarily missing.",
                    )
                )
                continue

            start, end, ts_conf = _neighbor_bounds(i, alignment.sentence_alignments, transcript)
            para_sim = para_scores.get(unit.para_index, 0.0)
            # Stronger confidence when the paragraph also looks bad.
            conf = clamp(0.55 + (1.0 - sim) * 0.3 + (1.0 - para_sim) * 0.15, 0.0, 1.0)
            if second_overall_sim is not None and second_overall_sim < sentence_threshold:
                conf = clamp(conf + 0.1, 0.0, 1.0)
            sev: Severity = "major"
            if is_proper_noun_only_diff(unit.text, a.best_window_text or ""):
                sev = _downgrade(sev)
                conf = clamp(conf - 0.1, 0.0, 1.0)
            needs_repair = conf >= repair_confidence_threshold

            counter += 1
            before, after = _context(i, alignment.sentence_alignments)
            issues.append(
                Issue(
                    issue_id=_id(chunk_id, counter),
                    type="missing_sentence",
                    severity=sev,
                    confidence=conf,
                    needs_repair=needs_repair,
                    needs_human_review=not needs_repair,
                    source_text=unit.text,
                    transcript_text=a.best_window_text,
                    context_before=before,
                    context_after=after,
                    estimated_start_seconds=start,
                    estimated_end_seconds=end,
                    timestamp_confidence=ts_conf,  # type: ignore[arg-type]
                    recommended_action=_recommended(sev, needs_repair),
                    # Genuinely absent (Whisper found almost no match): a fresh
                    # clip must be spliced in. A pre-patch LLM judge can still
                    # veto this if it sees the line is actually present.
                    repair_strategy_hint="insert",
                    notes=(
                        f"Best similarity {sim:.2f} below sentence threshold {sentence_threshold:.2f}; "
                        f"paragraph similarity {para_sim:.2f}."
                    ),
                )
            )
            continue

        # Mangled sentence
        if mangled_low <= sim < mangled_high:
            # Function-word-only deltas in the mangled band are transcription
            # noise (dropped "of"/"to", re-ordering), not a garble worth
            # re-rendering. Suppress to an advisory so it isn't auto-replaced.
            if a.word_diff_kind == "only_function_words":
                counter += 1
                seg0 = (
                    transcript.segments[a.best_segment_index]
                    if a.best_segment_index is not None
                    else None
                )
                s0 = a.best_window_start or (seg0.start if seg0 else 0.0)
                e0 = a.best_window_end or (seg0.end if seg0 else 0.0)
                before, after = _context(i, alignment.sentence_alignments)
                issues.append(
                    Issue(
                        issue_id=_id(chunk_id, counter),
                        type="mangled_sentence",
                        severity="minor",
                        confidence=0.3,
                        needs_repair=False,
                        needs_human_review=True,
                        source_text=unit.text,
                        transcript_text=a.best_window_text or (seg0.text if seg0 else ""),
                        context_before=before,
                        context_after=after,
                        estimated_start_seconds=s0,
                        estimated_end_seconds=e0,
                        timestamp_confidence="exact" if (s0 or e0) else "unknown",  # type: ignore[arg-type]
                        recommended_action="manually_listen",
                        repair_strategy_hint="none",
                        notes=(
                            f"Mid-band similarity {sim:.2f} but only function words differ "
                            f"(recall {a.content_word_recall:.2f}) — transcription noise, not a garble."
                        ),
                    )
                )
                continue

            seg = (
                transcript.segments[a.best_segment_index]
                if a.best_segment_index is not None
                else None
            )
            start = a.best_window_start or (seg.start if seg else 0.0)
            end = a.best_window_end or (seg.end if seg else 0.0)
            ts_conf = "exact" if (start or end) else "unknown"

            sev = "major" if sim < (mangled_low + mangled_high) / 2 else "minor"
            if is_proper_noun_only_diff(unit.text, a.best_window_text or (seg.text if seg else "")):
                sev = _downgrade(sev)

            conf = clamp(0.4 + (mangled_high - sim) * 0.8, 0.0, 0.85)
            needs_repair = conf >= repair_confidence_threshold and sev != "minor"

            counter += 1
            before, after = _context(i, alignment.sentence_alignments)
            issues.append(
                Issue(
                    issue_id=_id(chunk_id, counter),
                    type="mangled_sentence",
                    severity=sev,
                    confidence=conf,
                    needs_repair=needs_repair,
                    needs_human_review=not needs_repair,
                    source_text=unit.text,
                    transcript_text=a.best_window_text or (seg.text if seg else ""),
                    context_before=before,
                    context_after=after,
                    estimated_start_seconds=start,
                    estimated_end_seconds=end,
                    timestamp_confidence=ts_conf,  # type: ignore[arg-type]
                    recommended_action=_recommended(sev, needs_repair),
                    # Present but garbled → regenerate the whole sentence and
                    # replace its measured span (estimated_start/end). Replacing
                    # the span can't leave a doubled fragment the way insert can.
                    repair_strategy_hint="replace_span",
                    notes=f"Similarity {sim:.2f} between {mangled_low:.2f} and {mangled_high:.2f}.",
                )
            )

    # ---- Repeated text ----
    # A) Same source sentence wins two non-adjacent transcript segments with high sim.
    by_seg: Dict[int, List[int]] = {}
    for i, a in enumerate(alignment.sentence_alignments):
        if a.best_segment_index is None:
            continue
        if a.best_segment_similarity < 0.85:
            continue
        by_seg.setdefault(a.best_segment_index, []).append(i)
    # B) Consecutive transcript segments highly similar to each other.
    for j in range(len(transcript.segments) - 1):
        a_norm = normalize_for_compare(transcript.segments[j].text)
        b_norm = normalize_for_compare(transcript.segments[j + 1].text)
        if not a_norm or not b_norm:
            continue
        sim = fuzz.token_set_ratio(a_norm, b_norm) / 100.0
        if sim >= 0.92 and len(a_norm) >= min_missing_phrase_chars:
            counter += 1
            start = transcript.segments[j].start
            end = transcript.segments[j + 1].end
            conf = clamp(0.5 + (sim - 0.92) * 4.0, 0.0, 0.9)
            needs_repair = conf >= repair_confidence_threshold
            issues.append(
                Issue(
                    issue_id=_id(chunk_id, counter),
                    type="repeated_text",
                    severity="major",
                    confidence=conf,
                    needs_repair=needs_repair,
                    needs_human_review=not needs_repair,
                    source_text="",
                    transcript_text=f"{transcript.segments[j].text} || {transcript.segments[j+1].text}",
                    context_before="",
                    context_after="",
                    estimated_start_seconds=start,
                    estimated_end_seconds=end,
                    timestamp_confidence="exact",
                    recommended_action=_recommended("major", needs_repair),
                    notes=f"Consecutive transcript segments are {sim:.2f} similar to each other — likely repeat.",
                )
            )

    # ---- Extra / hallucinated transcript text ----
    for j, seg in enumerate(transcript.segments):
        if alignment.transcript_segment_usage[j] > 0:
            continue
        seg_norm = normalize_for_compare(seg.text)
        if len(seg_norm) < min_missing_phrase_chars:
            continue
        # Compute best similarity to *any* source sentence; if very low, hallucination.
        best = 0.0
        for u in source_units:
            if not u.norm:
                continue
            s = fuzz.token_set_ratio(seg_norm, u.norm) / 100.0
            if s > best:
                best = s
                if best >= 0.6:
                    break
        if best >= 0.4:
            continue
        counter += 1
        conf = clamp(0.45 + (0.4 - best) * 1.5, 0.0, 0.85)
        needs_repair = conf >= repair_confidence_threshold
        issues.append(
            Issue(
                issue_id=_id(chunk_id, counter),
                type="extra_text",
                severity="minor" if len(seg_norm.split()) < 6 else "major",
                confidence=conf,
                needs_repair=needs_repair,
                needs_human_review=not needs_repair,
                source_text="",
                transcript_text=seg.text,
                context_before="",
                context_after="",
                estimated_start_seconds=seg.start,
                estimated_end_seconds=seg.end,
                timestamp_confidence="exact",
                recommended_action="inspect_boundary",
                notes=f"Transcript segment has no source-side match (best sim {best:.2f}).",
            )
        )

    # ---- Whole-chunk low similarity fallback ----
    if alignment.overall_similarity < 0.6 and not issues:
        counter += 1
        issues.append(
            Issue(
                issue_id=_id(chunk_id, counter),
                type="low_similarity",
                severity="major",
                confidence=clamp(0.5 + (0.6 - alignment.overall_similarity), 0.0, 0.9),
                needs_repair=False,
                needs_human_review=True,
                source_text="",
                transcript_text="",
                context_before="",
                context_after="",
                estimated_start_seconds=0.0,
                estimated_end_seconds=transcript.duration,
                timestamp_confidence="unknown",
                recommended_action="manually_listen",
                notes=(
                    f"Whole-chunk similarity {alignment.overall_similarity:.2f} is low but no "
                    f"specific sentence-level issue fired. Recommend full human listen."
                ),
            )
        )

    # ---- Apply second-pass agreement boost ----
    if second_overall_sim is not None:
        for iss in issues:
            if iss.type in ("missing_sentence", "missing_paragraph") and second_overall_sim < 0.85:
                iss.confidence = clamp(iss.confidence + 0.05, 0.0, 1.0)
                if iss.confidence >= repair_confidence_threshold:
                    iss.needs_repair = True
                    iss.needs_human_review = False

    return issues
