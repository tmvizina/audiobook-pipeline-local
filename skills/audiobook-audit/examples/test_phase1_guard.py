#!/usr/bin/env python3
"""Phase-1 verification: function-word guard + replace-span hint + triage wiring.

Run:  python3 examples/test_phase1_guard.py
Exits non-zero on any failed assertion. No Whisper / network required — the
Transcript is synthesized and one AlignmentResult is hand-built so the detector's
guard branch is exercised deterministically.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SKILL = _HERE.parent
sys.path.insert(0, str(_SKILL / "src"))
# auto_triage + _common live in the sibling batch-pipeline skill.
sys.path.insert(0, str(_SKILL.parent / "audiobook-batch-pipeline" / "scripts"))

from audiobook_audit.align import AlignmentResult, SentenceAlignment, align_sentences  # noqa: E402
from audiobook_audit.detect import detect_issues  # noqa: E402
from audiobook_audit.models import Transcript, TranscriptSegment, WordTimestamp  # noqa: E402
from audiobook_audit.normalize import (  # noqa: E402
    build_source_units,
    normalize_for_compare as N,
    word_level_diff,
)

_fail = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _fail
    mark = "ok  " if cond else "FAIL"
    if not cond:
        _fail += 1
    print(f"  [{mark}] {label}" + (f"  — {detail}" if detail and not cond else ""))


def mk_transcript(sentences, chunk_id="t", wps=2.5) -> Transcript:
    """One Whisper segment per sentence, words evenly spaced."""
    segs, t, idx, full = [], 0.0, 0, []
    for s in sentences:
        words, seg_start = [], t
        for tok in s.split():
            words.append(WordTimestamp(word=tok, start=t, end=t + 1.0 / wps, probability=0.9))
            t += 1.0 / wps
        segs.append(TranscriptSegment(index=idx, start=seg_start, end=t, text=s, words=words))
        full.append(s)
        idx += 1
        t += 0.3
    return Transcript(
        chunk_id=chunk_id, language="en", duration=t, text=" ".join(full),
        segments=segs, model="test", compute_type="test", beam_size=1, temperature=0.0,
    )


def find_issue_for(issues, text):
    nt = N(text)
    for iss in issues:
        if N(iss.source_text) == nt:
            return iss
    return None


# ---------------------------------------------------------------------------
print("word_level_diff:")
check("dropped 'of' -> only_function_words",
      word_level_diff(N("the edge of the world"), N("the edge the world")).kind == "only_function_words")
check("dropped 'edge' -> content_word_missing",
      word_level_diff(N("the edge of the world"), N("the world")).kind == "content_word_missing")

# ---------------------------------------------------------------------------
print("\ndetect guard (hand-built alignment forces the branch):")
SRC = "And so it was decided. The dragon circled overhead twice."
units = build_source_units(SRC)
tx = mk_transcript(["it was decided", "the dragon circled overhead twice"])

# Case A: S0 flagged missing, but only function words differ + full content recall.
alA = AlignmentResult(
    sentence_alignments=[
        SentenceAlignment(units[0], 0, 0.40, "it was decided", 0.55, 0.0, 1.2,
                          is_missing=True, content_word_recall=1.0, word_diff_kind="only_function_words"),
        SentenceAlignment(units[1], 1, 0.98, "the dragon circled overhead twice", 0.98, 1.5, 3.5,
                          is_missing=False, content_word_recall=1.0, word_diff_kind="equal"),
    ],
    transcript_segment_usage=[1, 1], overall_similarity=0.85,
)
iss = find_issue_for(detect_issues("t", units, tx, alA), units[0].text)
check("function-word-only 'missing' is surfaced but not repaired", iss is not None and iss.needs_repair is False, str(iss))
check("...and hinted 'none' (triage will defer)", iss is not None and iss.repair_strategy_hint == "none", getattr(iss, "repair_strategy_hint", None))

# Case B: S0 genuinely missing a content word -> real insert.
alB = AlignmentResult(
    sentence_alignments=[
        SentenceAlignment(units[0], None, 0.20, "", 0.20, 0.0, 0.0,
                          is_missing=True, content_word_recall=0.0, word_diff_kind="content_word_missing"),
        SentenceAlignment(units[1], 1, 0.98, "the dragon circled overhead twice", 0.98, 1.5, 3.5,
                          is_missing=False, content_word_recall=1.0, word_diff_kind="equal"),
    ],
    transcript_segment_usage=[0, 1], overall_similarity=0.55,
)
iss = find_issue_for(detect_issues("t", units, tx, alB), units[0].text)
check("genuinely-absent sentence -> missing_sentence + insert hint",
      iss is not None and iss.type == "missing_sentence" and iss.repair_strategy_hint == "insert", str(iss))

# Case C: present but garbled (mid-band) content word -> replace_span.
alC = AlignmentResult(
    sentence_alignments=[
        SentenceAlignment(units[0], 0, 0.60, "and so it was decoded", 0.60, 0.0, 1.6,
                          is_missing=False, content_word_recall=0.5, word_diff_kind="content_word_missing"),
        SentenceAlignment(units[1], 1, 0.98, "the dragon circled overhead twice", 0.98, 1.5, 3.5,
                          is_missing=False, content_word_recall=1.0, word_diff_kind="equal"),
    ],
    transcript_segment_usage=[1, 1], overall_similarity=0.80,
)
iss = find_issue_for(detect_issues("t", units, tx, alC), units[0].text)
check("garbled sentence -> mangled_sentence + replace_span hint",
      iss is not None and iss.type == "mangled_sentence" and iss.repair_strategy_hint == "replace_span", str(iss))

# ---------------------------------------------------------------------------
print("\nauto_triage honors the hint:")
from auto_triage import triage_issue  # noqa: E402

base = dict(issue_id="c_001", source_text="The road had not forgiven them.",
            confidence=0.9, severity="major",
            estimated_start_seconds=10.0, estimated_end_seconds=12.5)

d_none = triage_issue({**base, "type": "missing_sentence", "repair_strategy_hint": "none"}, "c")
check("hint 'none' -> deferred (needs_review)", d_none.decision == "needs_review" and not d_none.is_actionable())

d_repl = triage_issue({**base, "type": "missing_sentence", "repair_strategy_hint": "replace_span"}, "c")
check("hint 'replace_span' -> replace whole span", d_repl.decision == "replace" and d_repl.patch_strategy == "replace")

d_ins = triage_issue({**base, "type": "missing_sentence", "repair_strategy_hint": "insert"}, "c")
check("hint 'insert' -> insert", d_ins.patch_strategy == "insert")

d_mang_none = triage_issue({**base, "type": "mangled_sentence", "repair_strategy_hint": "none"}, "c")
check("mangled hint 'none' -> deferred", d_mang_none.decision == "needs_review")

print()
if _fail:
    print(f"FAILED: {_fail} check(s)")
    sys.exit(1)
print("ALL PHASE-1 CHECKS PASSED")
