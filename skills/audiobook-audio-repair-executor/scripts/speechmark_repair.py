#!/usr/bin/env python3
"""speechmark_repair.py — deterministic, Whisper-independent reads on a repair
candidate's Speechify speech marks (Strategy 6 / S3 repair-side).

Pure helpers used by generate_speechify_repairs.py to *use* the marks the new
(/v1/audio/speech) endpoint returns for each regenerated candidate:

  * candidate_content_bounds_ms(marks)  -> (first_word_start_ms, last_word_end_ms)
        the EXACT content span -> a deterministic carry-trim address (S3 Risk 2b:
        trim at a real word boundary instead of a silence-detector guess).
  * candidate_completeness(marks, requested_text) -> float in [0,1]
        did the engine render all the requested words? An orthogonal-to-difflib
        best-of-N selection signal (S3 Risk 2: stop scoring on the metric we game).
  * candidate_has_doubling(marks) -> bool
        consecutive identical lexical tokens — an always-available doubling guard
        (the LLM-judge veto was offline this run; S3 Risk 2 / 4b).
  * candidate_cadence_wps(marks) -> float | None
        words/second — a cadence proxy for a seam check against neighbor audio
        (S3 Risk 4b / the "independent seam measure" assumed unbuilt in §8.iv).

HONESTY: marks are GENERATION METADATA, not a re-listen — these are ranking/QA
signals, never acceptance proof; Whisper + the ear still gate the final patch.
Cadence is timing-only (no pitch/energy), so it catches gross seam mismatches,
not subtle intonation.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Tuple

_STRIP = re.compile(r"[^a-z0-9']+")


def _norm(s: str) -> str:
    return _STRIP.sub("", s.lower())


def _toks(s: str) -> List[str]:
    return [t for t in (_norm(p) for p in s.split()) if t]


def _words(marks) -> List[Tuple[str, int, int]]:
    """Flatten marks (a sentence dict, or a list of them) to (value, start_ms, end_ms)."""
    sentences = marks if isinstance(marks, list) else [marks]
    out: List[Tuple[str, int, int]] = []
    for s in sentences:
        if not isinstance(s, dict):
            continue
        for w in s.get("chunks") or []:
            if not isinstance(w, dict):
                continue
            try:
                out.append(
                    (str(w.get("value", "")), int(w.get("start_time", 0)), int(w.get("end_time", 0)))
                )
            except (TypeError, ValueError):
                continue
    return out


def _lex(marks) -> List[Tuple[str, int, int]]:
    """Lexical word objects only (drops pure punctuation/markup like '"' or '\\n')."""
    return [(v, a, b) for (v, a, b) in _words(marks) if _norm(v)]


def candidate_content_bounds_ms(marks) -> Optional[Tuple[int, int]]:
    """(first lexical word start_ms, last lexical word end_ms), or None if empty.

    This is the deterministic trim address: a carried-then-trimmed candidate
    should be cut to these bounds rather than to a silence-detector guess.
    """
    lex = _lex(marks)
    if not lex:
        return None
    return lex[0][1], lex[-1][2]


def candidate_cadence_wps(marks) -> Optional[float]:
    """Lexical words per second across the candidate, or None if undeterminable."""
    lex = _lex(marks)
    if len(lex) < 2:
        return None
    span_s = (lex[-1][2] - lex[0][1]) / 1000.0
    return (len(lex) / span_s) if span_s > 0 else None


def candidate_has_doubling(marks) -> bool:
    """True if two consecutive lexical tokens are identical (a doubled-word
    fingerprint the engine emitted) — a deterministic stand-in for the offline
    LLM doubling veto."""
    lex = [_norm(v) for (v, _a, _b) in _lex(marks)]
    return any(a and a == b for a, b in zip(lex, lex[1:]))


def candidate_completeness(marks, requested_text: str) -> float:
    """Fraction of the requested words the engine actually rendered, in [0,1].

    1.0 when the full requested token sequence appears contiguously in the
    candidate's rendered words; otherwise a multiset recall. Orthogonal to the
    difflib/restored score the grader uses, so best-of-N can rank on a signal it
    is not gaming.
    """
    req = _toks(requested_text)
    if not req:
        return 1.0
    cand: List[str] = []
    for (v, _a, _b) in _lex(marks):
        cand.extend(_toks(v))
    n = len(req)
    for i in range(0, max(0, len(cand) - n + 1)):
        if cand[i : i + n] == req:
            return 1.0
    cc, rc = Counter(cand), Counter(req)
    found = sum(min(cc[t], rc[t]) for t in rc)
    return found / n


# ---------------------------------------------------------------------------
# Best-of-N candidate selection (S3 Change A) — pure orchestration.
# ---------------------------------------------------------------------------

def score_candidate(marks, requested_text: str) -> dict:
    """Score one candidate from its speech marks. Higher ``quality`` is better;
    ``quality`` is None when marks are absent (cannot rank on the speechmark
    signal). Doubling costs a flat 0.5 penalty so a complete-but-doubled take
    never outranks a complete-clean one."""
    if marks is None:
        return {"has_marks": False, "completeness": None, "doubled": None,
                "cadence_wps": None, "content_bounds_ms": None, "quality": None}
    comp = candidate_completeness(marks, requested_text)
    doubled = candidate_has_doubling(marks)
    return {
        "has_marks": True,
        "completeness": comp,
        "doubled": doubled,
        "cadence_wps": candidate_cadence_wps(marks),
        "content_bounds_ms": candidate_content_bounds_ms(marks),
        "quality": comp - (0.5 if doubled else 0.0),
    }


def candidate_accepted(score: dict, *, min_completeness: float = 1.0,
                       allow_doubling: bool = False) -> bool:
    """Accept gate: every requested word rendered and (unless allowed) no doubling.
    Returns False when marks are absent — a markless candidate cannot be certified
    by this signal (it defers to Whisper/the ear downstream)."""
    if not score.get("has_marks"):
        return False
    if score.get("doubled") and not allow_doubling:
        return False
    return (score.get("completeness") or 0.0) >= min_completeness


def select_best_index(scores: List[dict]) -> int:
    """Index of the best candidate: prefer has-marks, then no-doubling, then higher
    quality; ties resolve to the earliest draw. Markless candidates rank last."""
    best_i, best_key = 0, None
    for i, s in enumerate(scores):
        q = s.get("quality")
        key = (
            1 if s.get("has_marks") else 0,
            0 if s.get("doubled") else 1,
            q if q is not None else float("-inf"),
        )
        if best_key is None or key > best_key:
            best_key, best_i = key, i
    return best_i


def generate_best_of_n(generator, text: str, *, n: int = 1, retries: int = 0,
                       min_completeness: float = 1.0, allow_doubling: bool = False) -> dict:
    """Draw up to ``n`` (+ up to ``retries`` more) candidates from ``generator``,
    score each on its speech marks, and select the best. Stops EARLY on the first
    accepted candidate (so a good first take costs one call, not n).

    ``generator`` only needs ``synthesize_with_marks(text) -> (audio_bytes, marks)``,
    so this is unit-testable with a fake generator: **no file I/O and no network
    beyond the generator's own calls.** If the first candidate has NO marks (the
    endpoint didn't return them), ranking is impossible, so it short-circuits after
    one draw rather than spending more API calls. Returns::

        {chosen_index, audio, marks, accepted, draws_used, candidates: [score, ...]}
    """
    n = max(1, int(n))
    retries = max(0, int(retries))
    max_draws = n + retries
    cands: List[tuple] = []  # (audio, marks, score)
    accepted_idx: Optional[int] = None
    for i in range(max_draws):
        audio, marks = generator.synthesize_with_marks(text)
        score = score_candidate(marks, text)
        cands.append((audio, marks, score))
        if candidate_accepted(score, min_completeness=min_completeness, allow_doubling=allow_doubling):
            accepted_idx = i
            break
        if i == 0 and not score["has_marks"]:
            break  # can't rank without marks — don't burn more Speechify calls
    scores = [c[2] for c in cands]
    chosen = accepted_idx if accepted_idx is not None else select_best_index(scores)
    audio, marks, _ = cands[chosen]
    return {
        "chosen_index": chosen,
        "audio": audio,
        "marks": marks,
        "accepted": accepted_idx is not None,
        "draws_used": len(cands),
        "candidates": scores,
    }
