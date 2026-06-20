"""S1 span-level scoring primitive (Round 5 — built on S6's exact bounds).

Compute a source unit's OWN similarity to the audio over a specific time window —
the ``span_pre`` / ``span_post`` number Strategy 1 needs, instead of the chunk
mean that stays ~0.98 even when a line is missing. When S6 has localized the
unit to an exact ms window (``timestamp_confidence == "speechmark_exact"``, or a
Whisper ``"exact"`` window), score against just that window; otherwise the caller
should leave it unscored rather than guess.

Pure + leaf (duck-typed transcript, no faster-whisper import) so it unit-tests
without real audio. Reuses the audit's existing normalization + rapidfuzz so the
0.78/0.82 gates apply to the span score exactly as they do chunk-wide.
"""
from __future__ import annotations

from typing import List, Optional

from rapidfuzz import fuzz

from .normalize import normalize_for_compare

__all__ = ["span_text_in_window", "span_similarity", "span_cleared", "span_grade"]

# Default span-scale jitter floor (the C/D and D/F boundary). ~10x the observed
# chunk-scale audit non-determinism (±0.0005–0.002); S4 calibrates the real value.
DEFAULT_NOISE = 0.02


def _words_in_window(transcript, start_s: float, end_s: float) -> List[str]:
    """Transcript word texts whose [start,end] overlaps [start_s,end_s].

    Falls back to a segment's text when that segment carries no word timestamps
    (``--no-word-timestamps`` or a model that omits them)."""
    out: List[str] = []
    for seg in getattr(transcript, "segments", None) or []:
        words = getattr(seg, "words", None) or []
        if words:
            for w in words:
                ws, we = getattr(w, "start", None), getattr(w, "end", None)
                if ws is None or we is None:
                    continue
                if we >= start_s and ws <= end_s:  # interval overlap
                    out.append(getattr(w, "word", "") or "")
        else:
            ss = getattr(seg, "start", 0.0) or 0.0
            se = getattr(seg, "end", 0.0) or 0.0
            if se >= start_s and ss <= end_s:
                out.append(getattr(seg, "text", "") or "")
    return out


def span_text_in_window(transcript, start_s: float, end_s: float, *, pad_s: float = 0.15) -> str:
    """Heard text inside [start_s, end_s] (padded by ``pad_s`` each side)."""
    lo = max(0.0, start_s - pad_s)
    hi = end_s + pad_s
    return " ".join(t for t in _words_in_window(transcript, lo, hi) if t).strip()


def span_similarity(
    unit_text: str,
    transcript,
    *,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    pad_s: float = 0.15,
    compiled_reverse=None,
) -> float:
    """Similarity in [0,1] of ``unit_text`` vs the audio in [start_s, end_s].

    With a window, scores the unit against ONLY what was heard there — so a line
    absent from its own region reads low (unlike the ~0.98 chunk mean). Without a
    window (both None), scores against the whole transcript (a coarse fallback).
    """
    src = normalize_for_compare(unit_text, compiled_reverse)
    if not src:
        return 0.0
    if start_s is None or end_s is None:
        heard = normalize_for_compare(getattr(transcript, "text", "") or "")
    else:
        heard = normalize_for_compare(span_text_in_window(transcript, start_s, end_s, pad_s=pad_s))
    if not heard:
        return 0.0
    return fuzz.token_set_ratio(src, heard) / 100.0


def span_cleared(sim: float, gate: float) -> bool:
    """Did the span's own score clear its gate (sentence 0.78 / paragraph 0.82)?"""
    return sim >= gate


def span_grade(
    span_pre: float,
    span_post: float,
    gate: float,
    *,
    noise: float = DEFAULT_NOISE,
    collateral_ok: bool = True,
) -> str:
    """The S1 span-anchored A–F rubric (Strategy 1 §2c), as a pure function.

    Grades a repair by what happened to the TARGETED span, not the chunk mean:
      A — cleared AND span_post >= gate + 0.10 AND no collateral damage
      B — cleared (span_post >= gate) AND no collateral damage
      C — real partial fix: improved by >= noise but still below gate
      D — didn't engage: |span_post - span_pre| < noise (within jitter)
      F — regressed (delta <= -noise) OR collateral damage (a NEW span dropped
          below its gate, even if the targeted span cleared)

    ``collateral_ok=False`` forces F — the collateral guard is mandatory, so a
    patch that clears its own span while wrecking a neighbour cannot pass.
    """
    if not collateral_ok:
        return "F"
    delta = span_post - span_pre
    if span_post >= gate + 0.10:
        return "A"
    if span_post >= gate:
        return "B"
    if delta <= -noise:
        return "F"
    if delta >= noise:
        return "C"
    return "D"
