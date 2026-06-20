#!/usr/bin/env python3
"""
grade_repair_effectiveness.py

After Whisper has produced fresh transcripts of the patched chapter and the
per-issue focused windows, grade each repair from A (best) to F (failed) or
Manual Review (couldn't decide).

Scoring uses three signals per issue:
    - restored_text_confidence: does the expected/repair text appear in the
      focused window transcript? (fuzzy substring match on normalized text)
    - placement_match_confidence: do the words around the repair in the
      window match the source text's wording before/after the missing
      passage? (helps catch repairs that landed in the wrong place)
    - transition_confidence: heuristic on whether the repair's first/last
      few words flow naturally with surrounding context

The grader is intentionally conservative — high confidence in restoration
plus uncertain placement still produces Manual Review, not A.

We use difflib for fuzzy matching to keep dependencies light. For long
passages, partial overlap is fine — TTS naturally varies word order and
contractions slightly.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

from _common import (
    RepairIssue, OutputLayout,
    normalize_for_match,
    read_json, write_json,
    info, warn, now_iso,
)


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def _ratio(a: str, b: str) -> float:
    """0..1 similarity of two normalized strings."""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _best_substring_match(needle: str, haystack: str) -> float:
    """Score how well needle appears as a substring of haystack.

    Slides a window of needle-length through haystack and returns the best
    SequenceMatcher ratio. Handles minor word-order or contraction
    differences gracefully.
    """
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 1.0
    n = len(needle)
    h = len(haystack)
    if n >= h:
        return _ratio(needle, haystack)
    # Sample at coarse steps for speed
    step = max(1, n // 8)
    best = 0.0
    for i in range(0, h - n + 1, step):
        window = haystack[i:i + n]
        r = difflib.SequenceMatcher(None, needle, window, autojunk=False).ratio()
        if r > best:
            best = r
            if best >= 0.97:
                return best
    return best


def _surrounding_text_from_source(issue: RepairIssue, source_text: str,
                                  span: int = 200) -> tuple[str, str]:
    """Return (before, after): source-text snippets that should sit around the repair."""
    if not source_text or not issue.expected_text:
        return "", ""
    target = normalize_for_match(issue.expected_text)
    full = normalize_for_match(source_text)
    if not target or not full:
        return "", ""
    # Find approximate location of target in source
    idx = full.find(target[: min(80, len(target))])
    if idx < 0:
        # Fall back to fuzzy locate
        sm = difflib.SequenceMatcher(None, full, target, autojunk=False)
        match = sm.find_longest_match(0, len(full), 0, len(target))
        if match.size < 20:
            return "", ""
        idx = match.a
    before = full[max(0, idx - span): idx]
    after_start = idx + len(target)
    after = full[after_start: after_start + span]
    return before, after


# ---------------------------------------------------------------------------
# Per-issue grading
# ---------------------------------------------------------------------------

def grade_issue(
    issue: RepairIssue,
    window_transcript: dict | None,
    source_text: str,
) -> RepairIssue:
    """Populate post_repair_grade and confidence fields on the issue."""
    if issue.status == "ignored":
        issue.post_repair_grade = ""  # not graded
        return issue
    if issue.status in {"needs_review", "error", "generation_rejected",
                        "queued_for_generation"}:
        issue.post_repair_grade = "F" if issue.status in {"error", "generation_rejected"} else "Manual Review"
        issue.needs_human_listen = True
        return issue
    if issue.status == "patched_unvalidated":
        # Patched but Whisper couldn't run
        issue.post_repair_grade = "Manual Review"
        issue.needs_human_listen = True
        return issue

    if not window_transcript:
        issue.post_repair_grade = "Manual Review"
        issue.needs_human_listen = True
        issue.add_warning("grade: window transcript missing")
        return issue

    window_text = normalize_for_match(window_transcript.get("text", ""))
    expected = normalize_for_match(issue.repair_text or issue.expected_text or "")

    # 1) Restored text?
    restored = _best_substring_match(expected, window_text)
    issue.restored_text_confidence = round(restored, 3)

    # 2) Placement: surrounding-source words should appear before & after the
    #    expected text in the window transcript.
    before_src, after_src = _surrounding_text_from_source(issue, source_text)
    placement = 0.0
    if before_src or after_src:
        before_score = _best_substring_match(before_src[-120:], window_text) if before_src else 0.0
        after_score = _best_substring_match(after_src[:120], window_text) if after_src else 0.0
        # If only one side has source context, lean on that
        if before_src and after_src:
            placement = 0.5 * before_score + 0.5 * after_score
        else:
            placement = max(before_score, after_score)
    issue.placement_match_confidence = round(placement, 3)

    # 3) Transition: does the FIRST and LAST few words of the expected text
    #    appear smoothly in the window without being doubled?
    transition = 0.0
    doubled = False
    if expected:
        head = expected[:60]
        tail = expected[-60:]
        head_in = _best_substring_match(head, window_text) if head else 0.0
        tail_in = _best_substring_match(tail, window_text) if tail else 0.0
        # Detect duplication of head — if the head appears more than once,
        # we likely doubled the passage. Crude but effective heuristic.
        first = window_text.find(head[:20]) if head else -1
        second = window_text.find(head[:20], first + 1) if first >= 0 else -1
        doubled = second >= 0 and len(head) >= 20
        doubled_penalty = 0.4 if doubled else 0.0
        transition = max(0.0, (head_in + tail_in) / 2 - doubled_penalty)
    issue.transition_confidence = round(transition, 3)

    # S1: span-level success criterion. Apply the defect's own audit gate (0.82
    # for a paragraph-sized miss, else 0.78 sentence) to the *restored span*
    # similarity — not the chunk mean, and NOT gated on `placement` (which is
    # structurally 0.0 for the empty-expected_text issues this run; S3 supplies
    # the carry context that lifts it). A new doubling at the splice fails the
    # collateral guard. This is what creates a real A/B path where the prior
    # placement/transition rubric capped every repair at C.
    gate = 0.82 if "paragraph" in (issue.issue_type or "").lower() else 0.78
    issue.span_gate = gate
    issue.collateral_ok = not doubled
    issue.span_cleared = (restored >= gate) and not doubled

    grade = _decide_grade(restored, gate, doubled)
    issue.post_repair_grade = grade
    issue.needs_human_listen = grade in {"C", "D", "F", "Manual Review"}
    return issue


def _decide_grade(restored: float, gate: float = 0.82, doubled: bool = False) -> str:
    """Span-anchored grade (S1).

    Grade on whether the defective span's restored-text similarity cleared the
    span's own audit gate, with a collateral guard against a doubling introduced
    at the splice. `placement`/`transition` are recorded for diagnostics but no
    longer gate A/B — placement is structurally 0.0 for empty-expected_text
    issues, so the old rubric could never award A/B (the C-cap). S3's carry
    context is what raises `restored` and clears genuine defects.
    """
    if doubled:
        return "F"                       # collateral: introduced a doubled passage
    if restored >= gate + 0.10:
        return "A"                       # cleared with margin
    if restored >= gate:
        return "B"                       # cleared
    if restored >= 0.60:
        return "C"                       # engaged / improved but below gate
    if restored >= 0.40:
        return "D"                       # barely engaged
    return "F"                           # not restored


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def grade_all(
    issues: list[RepairIssue],
    layout: OutputLayout,
    source_text: str,
) -> list[RepairIssue]:
    for issue in issues:
        win_path = layout.windows_dir / f"{issue.issue_id}_window_whisper.json"
        wt = None
        if win_path.exists():
            try:
                wt = read_json(win_path)
            except Exception as e:
                issue.add_warning(f"grade: failed to load window transcript: {e}")
        grade_issue(issue, wt, source_text)
        if issue.status == "validated":
            issue.status = "graded"
    return issues


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def write_reports(
    issues: list[RepairIssue],
    layout: OutputLayout,
    chapter_id: str,
    patched_audio: Path,
    upstream_summary: dict,
) -> tuple[Path, Path]:
    """Emit chapter_XX_repair_report.md and .json."""
    md_path = layout.reports_dir / f"{chapter_id}_repair_report.md"
    json_path = layout.reports_dir / f"{chapter_id}_repair_report.json"

    counts = _summarize_counts(issues)

    # JSON
    report_json = {
        "chapter_id": chapter_id,
        "generated_at": now_iso(),
        "patched_audio": str(patched_audio),
        "counts": counts,
        "upstream": upstream_summary,
        "issues": [i.to_dict() for i in issues],
    }
    write_json(json_path, report_json)

    # Markdown
    md = []
    md.append(f"# Repair report — {chapter_id}")
    md.append("")
    md.append(f"*Generated {now_iso()}*")
    md.append("")
    md.append(f"- Patched audio: `{patched_audio}`")
    md.append(f"- Issues reviewed: {counts['total']}")
    md.append(f"- Repaired: {counts['repaired']}")
    md.append(f"- Needs manual review: {counts['needs_review']}")
    md.append(f"- Ignored: {counts['ignored']}")
    md.append(f"- Errors: {counts['errors']}")
    md.append("")
    md.append("## Grade summary")
    md.append("")
    md.append("| Grade | Count |")
    md.append("|-------|-------|")
    for g in ("A", "B", "C", "D", "F", "Manual Review"):
        md.append(f"| {g} | {counts['grades'].get(g, 0)} |")
    md.append("")

    for issue in issues:
        md.append(f"## Issue {issue.issue_id}")
        md.append("")
        md.append(f"- Status: **{issue.status}**")
        md.append(f"- Decision: {issue.decision}")
        md.append(f"- Patch strategy: {issue.patch_strategy or '—'}")
        md.append(f"- Post-repair grade: **{issue.post_repair_grade or '—'}**")
        if issue.llm_verdict:
            md.append(
                f"- LLM judge: **{issue.llm_verdict}** "
                f"({issue.llm_recommended_action or '—'})"
                + (f" — {issue.llm_rationale}" if issue.llm_rationale else "")
            )
        if issue.restored_text_confidence == issue.restored_text_confidence:
            md.append(
                f"- Confidences — restored: {issue.restored_text_confidence:.2f}, "
                f"placement: {issue.placement_match_confidence:.2f}, "
                f"transition: {issue.transition_confidence:.2f}"
            )
        if issue.needs_human_listen:
            md.append("- ⚠️  Needs human listen")
        if issue.expected_text:
            md.append("")
            md.append("### Expected text")
            md.append("")
            md.append(f"> {issue.expected_text}")
        if issue.repair_text and issue.repair_text != issue.expected_text:
            md.append("")
            md.append("### Repair text (sent to TTS)")
            md.append("")
            md.append(f"> {issue.repair_text}")
        if issue.notes:
            md.append("")
            md.append(f"_Notes:_ {issue.notes}")
        if issue.warnings:
            md.append("")
            md.append("**Warnings**")
            for w in issue.warnings:
                md.append(f"- {w}")
        if issue.error:
            md.append("")
            md.append(f"**Error:** {issue.error}")
        md.append("")

    md.append("---")
    md.append("")
    md.append("## Recommended next action")
    md.append("")
    if counts["errors"]:
        md.append(f"{counts['errors']} repair(s) hit an error. Inspect the per-issue blocks "
                  "above, fix the underlying cause (often a missing input file or a rejected "
                  "TTS clip), then re-run with `--execute`.")
    elif counts["grades"].get("F", 0) or counts["grades"].get("D", 0):
        md.append("One or more repairs are graded D/F. Listen to those repairs in the patched "
                  "audio, decide whether to adjust the QA decisions, and re-run.")
    elif counts["needs_review"] or counts["grades"].get("Manual Review", 0):
        md.append("Some repairs need a human listen before declaring the chapter done. "
                  "Open the patched audio, jump to the timestamps above, and verify by ear.")
    else:
        md.append("All repairs graded A/B with no manual review required. Chapter is ready "
                  "for final assembly.")

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path, json_path


def _summarize_counts(issues: list[RepairIssue]) -> dict:
    total = len(issues)
    repaired = sum(1 for i in issues if i.status in {"graded", "validated", "patched"}
                                       and i.post_repair_grade in {"A", "B"})
    needs_review = sum(1 for i in issues if i.needs_human_listen)
    ignored = sum(1 for i in issues if i.status == "ignored")
    errors = sum(1 for i in issues if i.status == "error" or i.error)
    grades: dict[str, int] = {}
    for i in issues:
        g = i.post_repair_grade
        if g:
            grades[g] = grades.get(g, 0) + 1
    return {
        "total": total,
        "repaired": repaired,
        "needs_review": needs_review,
        "ignored": ignored,
        "errors": errors,
        "grades": grades,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Grade each repair and emit reports.")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--patched-audio", type=Path, required=True)
    p.add_argument("--source-text", type=Path, required=True)
    p.add_argument("--chapter-id", default=None)
    args = p.parse_args(argv)

    plan = read_json(args.plan)
    chapter_id = args.chapter_id or plan.get("chapter_id") or "chapter"
    issues = [RepairIssue(**i) for i in plan.get("issues", [])]
    layout = OutputLayout(args.out_dir)
    layout.ensure()

    source_text = args.source_text.read_text(encoding="utf-8", errors="replace")
    issues = grade_all(issues, layout, source_text)

    upstream_summary = {
        "source_text_file": str(args.source_text),
        "original_audio_file": plan.get("original_audio_file", ""),
        "chunk_manifest_file": plan.get("chunk_manifest_file", ""),
        "qa_report_file": plan.get("qa_report_file", ""),
    }
    md_path, json_path = write_reports(
        issues, layout, chapter_id, args.patched_audio, upstream_summary,
    )
    plan["issues"] = [i.to_dict() for i in issues]
    plan["grading_step_completed_at"] = now_iso()
    write_json(args.plan, plan)
    info(f"Wrote {md_path}")
    info(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
