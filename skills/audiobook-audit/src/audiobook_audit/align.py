"""Pass 2: align source sentences (and paragraphs) to transcript segments.

Strategy:
  - For each source sentence, find the transcript segment with the highest
    `token_set_ratio` (rapidfuzz) against its normalized form.
  - Enforce *monotonicity-ish*: when scanning sentences in order, prefer
    transcript segments at or after the last-matched index, but allow falling
    back to a slightly earlier index if the unconstrained best is much better
    (handles slight reorderings from Whisper segmentation).
  - We also produce a "best transcript span" for each sentence by sliding a
    window of N words across the transcript word-stream — this gives tighter
    timestamps than segment-level matches when word timestamps exist.

Returned data is consumed by detect.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from rapidfuzz import fuzz

from .models import Transcript, TranscriptSegment
from .normalize import SourceUnit, normalize_for_compare, word_level_diff


@dataclass
class SentenceAlignment:
    source: SourceUnit
    best_segment_index: Optional[int]
    best_segment_similarity: float
    best_window_text: str
    best_window_similarity: float
    best_window_start: float
    best_window_end: float
    # True when this sentence was *not* matched anywhere above the threshold.
    is_missing: bool = False
    # Fraction of the source sentence's *content* (non-function) words that
    # appear in the best transcript evidence. ~1.0 means every content word is
    # present and any low similarity is filler/function-word loss, not a real
    # missing-audio defect. -1.0 = not computed (empty source).
    content_word_recall: float = -1.0
    # Coarse classification of the source↔transcript delta (see
    # normalize.word_level_diff): "only_function_words" is the suppress signal.
    word_diff_kind: str = ""


@dataclass
class AlignmentResult:
    sentence_alignments: List[SentenceAlignment]
    transcript_segment_usage: List[int] = field(default_factory=list)
    overall_similarity: float = 0.0  # token_set_ratio on full normalized texts


def _segment_norm(seg: TranscriptSegment) -> str:
    return normalize_for_compare(seg.text)


def _segments_norm_cache(transcript: Transcript) -> List[str]:
    return [_segment_norm(s) for s in transcript.segments]


def _best_segment_for(
    source_norm: str,
    seg_norms: List[str],
    *,
    start_idx: int,
    look_ahead: int = 6,
) -> Tuple[int, float]:
    """Pick the best transcript segment for a sentence within a sliding window.

    Returns (index, similarity 0..100). If `seg_norms` is empty, (-1, 0)."""
    if not seg_norms or not source_norm:
        return -1, 0.0

    end_idx = min(len(seg_norms), start_idx + look_ahead)
    window = list(range(start_idx, end_idx))
    # Also allow a tiny backward look in case Whisper split mid-sentence.
    for i in range(max(0, start_idx - 2), start_idx):
        window.append(i)

    best_idx = -1
    best_score = 0.0
    for i in window:
        score = fuzz.token_set_ratio(source_norm, seg_norms[i])
        if score > best_score:
            best_score = score
            best_idx = i

    # Fallback: globally best, used to decide "really missing" vs. "out of order".
    if best_score < 60:
        for i, sn in enumerate(seg_norms):
            score = fuzz.token_set_ratio(source_norm, sn)
            if score > best_score:
                best_score = score
                best_idx = i

    return best_idx, best_score


def _best_word_window(
    source_norm: str,
    transcript: Transcript,
) -> Tuple[str, float, float, float]:
    """Slide a window of word timestamps to find the tightest match for a sentence.

    Returns (window_text, similarity, start_seconds, end_seconds).
    Falls back to ("", 0.0, 0.0, 0.0) if there are no word timestamps.
    """
    words = [w for seg in transcript.segments for w in seg.words]
    if not words or not source_norm:
        return "", 0.0, 0.0, 0.0

    target_len = max(3, len(source_norm.split()))
    # Window sizes: target, +/- 3 — keeps it cheap.
    sizes = sorted({max(3, target_len - 3), target_len, target_len + 3})

    best = ("", 0.0, 0.0, 0.0)
    for size in sizes:
        if size > len(words):
            continue
        for i in range(0, len(words) - size + 1):
            window = words[i : i + size]
            text = " ".join(w.word for w in window).strip()
            score = fuzz.token_set_ratio(source_norm, normalize_for_compare(text))
            if score > best[1]:
                best = (text, score, window[0].start, window[-1].end)
    return best


def align_sentences(
    source_units: List[SourceUnit],
    transcript: Transcript,
    *,
    sentence_threshold: float = 0.78,
) -> AlignmentResult:
    seg_norms = _segments_norm_cache(transcript)
    usage = [0] * len(seg_norms)
    out: List[SentenceAlignment] = []

    cursor = 0
    for unit in source_units:
        if not unit.norm:
            # Empty after normalization — skip silently.
            out.append(
                SentenceAlignment(
                    source=unit,
                    best_segment_index=None,
                    best_segment_similarity=0.0,
                    best_window_text="",
                    best_window_similarity=0.0,
                    best_window_start=0.0,
                    best_window_end=0.0,
                    is_missing=False,
                )
            )
            continue

        seg_idx, seg_score = _best_segment_for(unit.norm, seg_norms, start_idx=cursor)
        win_text, win_score, win_start, win_end = _best_word_window(unit.norm, transcript)

        sim_norm = max(seg_score, win_score) / 100.0
        is_missing = sim_norm < sentence_threshold and seg_score < 50

        # Content-word recall against the strongest available evidence. The
        # window is length-matched to the sentence (and spans Whisper segment
        # boundaries), so a fully-present sentence keeps recall ~1.0 even when a
        # function word was dropped. detect.py uses this to suppress
        # function-word-only "defects".
        if win_score >= seg_score:
            evidence_norm = normalize_for_compare(win_text)
        else:
            evidence_norm = seg_norms[seg_idx] if seg_idx >= 0 else ""
        wd = word_level_diff(unit.norm, evidence_norm)

        out.append(
            SentenceAlignment(
                source=unit,
                best_segment_index=seg_idx if seg_idx >= 0 else None,
                best_segment_similarity=seg_score / 100.0,
                best_window_text=win_text,
                best_window_similarity=win_score / 100.0,
                best_window_start=win_start,
                best_window_end=win_end,
                is_missing=is_missing,
                content_word_recall=wd.content_recall,
                word_diff_kind=wd.kind,
            )
        )

        if seg_idx >= 0 and seg_score >= 60:
            usage[seg_idx] += 1
            # Nudge cursor forward but allow re-use for short segments.
            cursor = max(cursor, seg_idx)

    src_concat = " ".join(u.norm for u in source_units if u.norm)
    tx_concat = " ".join(seg_norms)
    overall = fuzz.token_set_ratio(src_concat, tx_concat) / 100.0 if src_concat and tx_concat else 0.0

    return AlignmentResult(
        sentence_alignments=out,
        transcript_segment_usage=usage,
        overall_similarity=overall,
    )


def align_paragraphs(
    source_units: List[SourceUnit],
    transcript: Transcript,
    *,
    paragraph_threshold: float = 0.82,
) -> List[Tuple[int, float, str]]:
    """Pass-3 consensus strategy: group source by paragraph, score each paragraph
    against the *whole* transcript using token_set_ratio. Returns
    [(para_index, similarity, matched_transcript_text)]."""
    by_para: dict[int, List[SourceUnit]] = {}
    for u in source_units:
        by_para.setdefault(u.para_index, []).append(u)

    tx_norm = normalize_for_compare(transcript.text)
    out: List[Tuple[int, float, str]] = []
    for p_idx, units in sorted(by_para.items()):
        para_norm = normalize_for_compare(" ".join(u.text for u in units))
        score = fuzz.token_set_ratio(para_norm, tx_norm) / 100.0 if para_norm and tx_norm else 0.0
        out.append((p_idx, score, units[0].para_text))
    return out
