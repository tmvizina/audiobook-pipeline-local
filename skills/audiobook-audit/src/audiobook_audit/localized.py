"""Localized-garble detector (Round 5).

Catches a sub-sentence garble that the sentence/chunk similarity dilutes above
the gate — the `ch01_0016` case where "Bahamut" was rendered as a garble Whisper
heard as "the Ha-Ha-Ha", yet the ~40-word sentence still scored 0.98 and passed.

**Speechmark-INDEPENDENT** by design: it aligns the source sentence to its best
Whisper transcript window (word-token alignment via difflib) and flags any
CONTENT-word region that was replaced/dropped with low similarity. So it works
even when the speechmarks are malformed (as the simba-3.0 marks are), using only
the Whisper transcript the audit already produces.

This is a *primary* detector (it raises new flags), unlike S1/S6 which only
enrich flags the sentence pass already raised.
"""
from __future__ import annotations

import difflib
from typing import List, Tuple

from rapidfuzz import fuzz

from .models import Issue
from .normalize import normalize_for_compare
from .utils import clamp

__all__ = ["find_garbled_spans", "detect_localized_garbles"]

# Function words we never flag on their own — Whisper routinely drops/swaps these
# and they are not where a meaningful garble lives.
_STOPWORDS = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "for", "with",
    "his", "her", "its", "he", "she", "it", "they", "we", "you", "was", "were",
    "is", "are", "be", "been", "as", "that", "this", "who", "whom", "which",
    "him", "them", "from", "by", "but", "not", "had", "has", "have", "did", "do",
    "so", "too", "only", "then", "than", "when", "what", "if", "i", "into", "up",
}

# Suppress a garble flag when the heard tokens, CONCATENATED, ~match the source
# word(s): Whisper merely split a correct pronunciation into pieces (e.g. the
# respelling "amrik"/"AM-rik" -> "a m rick" -> concat "amrick" ≈ "amrik"). That is
# a transcription artifact, not a garble. A true garble's concat won't match
# (e.g. "the ha ha ha" -> "thehahaha" vs "bahamut").
_CONCAT_MATCH_SUPPRESS = 0.72


def _has_repetition(tokens: List[str]) -> bool:
    """True if the heard side carries a stutter signature — a token repeated
    consecutively, or any token appearing >= 3 times. This is the fingerprint of
    a garble like "bahaaaaashh" that Whisper renders as "the Ha-Ha-Ha"."""
    for x, y in zip(tokens, tokens[1:]):
        if x == y:
            return True
    counts: dict = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return any(v >= 3 for v in counts.values())


def find_garbled_spans(
    source_text: str,
    heard_text: str,
    *,
    compiled_reverse=None,
    min_content_len: int = 4,
) -> List[Tuple[str, str, float, str]]:
    """Token-align ``source_text`` against ``heard_text`` and return content-word
    regions that bear a GARBLE SIGNATURE: ``[(src_phrase, heard_phrase, sim, reason)]``.

    Raw similarity is deliberately NOT the gate — a true garble (``Bahamut`` →
    "the Ha-Ha-Ha") can score *higher* than a correctly-pronounced respelled name
    transcribed as a near word (``Dossi`` → "Darcy"), because of incidental letter
    overlap. So a region is flagged only when a content word (len >=
    ``min_content_len``, not a stopword) on the source side is:
      * **dropped** — replaced by nothing, OR
      * **stutter/repetition** — the heard side repeats a token (the "Ha-Ha-Ha"
        fingerprint), OR
      * **expanded** — a single source word became >= 3 heard tokens.
    A plain 1↔1 substitution is NOT flagged (indistinguishable from a correct
    pronunciation Whisper spelled as a different real word — avoids false flags on
    respelled names). ``sim`` is reported for context only.
    """
    a = normalize_for_compare(source_text, compiled_reverse).split()
    b = normalize_for_compare(heard_text).split()
    if not a:
        return []
    out: List[Tuple[str, str, float, str]] = []
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag not in ("replace", "delete"):
            continue
        src_side = a[i1:i2]
        heard_side = b[j1:j2]
        if not any(len(t) >= min_content_len and t not in _STOPWORDS for t in src_side):
            continue
        if not heard_side:
            reason = "dropped"
        elif _has_repetition(heard_side):
            reason = "stutter/repetition"
        elif len(src_side) == 1 and len(heard_side) >= 3:
            reason = f"single word expanded to {len(heard_side)} tokens"
        else:
            continue  # plain substitution — not a confident garble, skip
        if heard_side and fuzz.ratio("".join(heard_side), "".join(src_side)) / 100.0 >= _CONCAT_MATCH_SUPPRESS:
            continue  # heard tokens are the same word split by Whisper (e.g. amrik -> "a m rick")
        src_phrase = " ".join(src_side)
        heard_phrase = " ".join(heard_side)
        sim = (fuzz.token_set_ratio(src_phrase, heard_phrase) / 100.0) if heard_side else 0.0
        out.append((src_phrase, heard_phrase, round(sim, 3), reason))
    return out


def _heard_tokens_with_times(transcript):
    """Flatten the transcript into (token, (start_s, end_s)) parallel lists using
    Whisper WORD timestamps (falling back to segment text/time when a segment has
    no word timestamps). The token order matches normalize_for_compare(text)."""
    toks: List[str] = []
    times: List[Tuple] = []
    for seg in getattr(transcript, "segments", None) or []:
        words = getattr(seg, "words", None) or []
        if words:
            for w in words:
                ws, we = getattr(w, "start", None), getattr(w, "end", None)
                for t in normalize_for_compare(getattr(w, "word", "") or "").split():
                    toks.append(t)
                    times.append((ws, we))
        else:
            ss, se = getattr(seg, "start", 0.0), getattr(seg, "end", 0.0)
            for t in normalize_for_compare(getattr(seg, "text", "") or "").split():
                toks.append(t)
                times.append((ss, se))
    return toks, times


def detect_localized_garbles(
    chunk_id: str,
    source_units,
    transcript,
    *,
    compiled_reverse=None,
    min_content_len: int = 3,
    confident_len: int = 4,
    confirm_transcript=None,
    start_index: int = 0,
) -> List[Issue]:
    """Flag localized garbles by aligning the WHOLE source against the WHOLE
    transcript (not per-sentence windows, which truncate and cause false drops).

    For each replace/delete region carrying a garble signature (stutter/drop/
    expansion) on a content word, emit a ``mangled_sentence`` issue (whole-sentence
    ``replace_span`` repair) for the enclosing source sentence, timestamped from the
    Whisper word timings. Duck-typed on ``source_units`` (need ``.text``) and
    ``transcript`` (need ``.segments[].words[].{word,start,end}`` or segment text),
    so it is unit-testable without a real Whisper run.
    """
    src_tokens: List[str] = []
    src_sent: List[int] = []
    for si, u in enumerate(source_units or []):
        for t in normalize_for_compare(getattr(u, "text", "") or "", compiled_reverse).split():
            src_tokens.append(t)
            src_sent.append(si)
    if not src_tokens:
        return []
    heard_tokens, heard_times = _heard_tokens_with_times(transcript)
    confirm_set = set(_heard_tokens_with_times(confirm_transcript)[0]) if confirm_transcript is not None else None

    issues: List[Issue] = []
    n = start_index
    sm = difflib.SequenceMatcher(a=src_tokens, b=heard_tokens, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag not in ("replace", "delete"):
            continue
        src_side = src_tokens[i1:i2]
        heard_side = heard_tokens[j1:j2]
        if not any(len(t) >= min_content_len and t not in _STOPWORDS for t in src_side):
            continue
        if not heard_side:
            reason = "dropped"
        elif _has_repetition(heard_side):
            reason = "stutter/repetition"
        elif len(src_side) == 1 and len(heard_side) >= 3:
            reason = f"single word expanded to {len(heard_side)} tokens"
        else:
            continue  # plain substitution — not a confident garble (skip)
        if heard_side and fuzz.ratio("".join(heard_side), "".join(src_side)) / 100.0 >= _CONCAT_MATCH_SUPPRESS:
            continue  # Whisper split a correct pronunciation (e.g. amrik -> "a m rick")

        # Timestamp from the heard word timings (or the neighbour for a pure drop).
        start = end = None
        if heard_side and j1 < len(heard_times):
            start = heard_times[j1][0]
            end = heard_times[min(j2, len(heard_times)) - 1][1]
        elif heard_times:
            k = min(max(j1 - 1, 0), len(heard_times) - 1)
            start, end = heard_times[k]

        si = src_sent[i1] if i1 < len(src_sent) else 0
        src_text = getattr(source_units[si], "text", "") if si < len(source_units) else ""
        heard_phrase = " ".join(heard_side)
        sim = (fuzz.token_set_ratio(" ".join(src_side), heard_phrase) / 100.0) if heard_side else 0.0
        content = [t for t in src_side if len(t) >= min_content_len and t not in _STOPWORDS]
        tier = "confident" if any(len(t) >= confident_len for t in content) else "aggressive"
        # Aggressive (short-word) flags auto-repair ONLY when CONFIRMED by a second
        # Whisper pass — at least one content word also absent from the consensus
        # transcript (a one-pass Whisper drop usually won't reproduce). Without a
        # confirm pass, aggressive stays advisory (needs_review), never auto-patched.
        confirmed = True if tier == "confident" else (
            confirm_set is not None and any(t not in confirm_set for t in content))
        egregious = reason in ("dropped", "stutter/repetition")
        needs_repair = egregious and (tier == "confident" or confirmed)
        tag = (", confirmed" if (tier == "aggressive" and confirmed)
               else ", unconfirmed" if tier == "aggressive" else "")
        n += 1
        issues.append(
            Issue(
                issue_id=f"{chunk_id}_{n:03d}",
                type="mangled_sentence",
                severity="major" if needs_repair else "minor",
                confidence=clamp(0.6 if needs_repair else 0.4, 0.0, 0.9),
                needs_repair=needs_repair,
                needs_human_review=not needs_repair,
                source_text=src_text,
                transcript_text=heard_phrase,
                estimated_start_seconds=start or 0.0,
                estimated_end_seconds=end or 0.0,
                timestamp_confidence="exact" if (start or end) else "approximate",  # type: ignore[arg-type]
                recommended_action="regenerate_clip" if needs_repair else "manually_listen",
                repair_strategy_hint="replace_span",
                notes=(
                    f'Localized garble [{reason}, {tier}{tag}]: source "{" ".join(src_side)}" '
                    f'heard as "{heard_phrase or "(nothing here)"}" (region sim {sim:.2f}); '
                    f"caught by whole-chunk alignment."
                ),
            )
        )
    return issues
