#!/usr/bin/env python3
"""
parse_repair_report.py

Parse a QA Markdown report (with the user's decisions written into it) into a
list of structured RepairIssue records.

The QA report is treated as the authoritative source of "what's wrong" and the
user's annotations inside it are treated as "what to do about it." This module
does no audio I/O; it just reads text and produces a list of issues.

Recognized issue block shape (the parser is forgiving — see TOLERANT_PARSING):

    ## Issue ch05_missing_003

    Type: missing text
    Confidence: high
    Expected text: "..."
    Observed transcript: "..."
    Approximate timestamp: 734.22
    Original chunk ID: chapter_05_chunk_018
    Original chunk file: audio/chunks/chapter_05/chapter_05.part-018.mp3
    Range start: 730.50          (optional, for replace)
    Range end:   738.95          (optional, for replace)

    Decision: regenerate
    Repair text: Use the missing text exactly as shown.
    Patch strategy: insert
    Notes: place before the line beginning "The road narrowed..."

Decision grammar
----------------
Each issue must have a `Decision:` line. The value (case-insensitive,
underscores or spaces) must be one of the values in DECISIONS in _common.

`Repair text:` is optional. Two convention strings keep it concise:
    - "Use the missing text exactly as shown" / "Use missing text"
        → use issue.missing_text or issue.expected_text verbatim
    - "Use expected text"
        → use issue.expected_text verbatim
Anything else is treated as the literal prose to synthesize.

`Patch strategy:` is optional; if absent the parser infers one from the issue
type (missing_text → insert, clipped_ending → append, etc.).

Tolerant parsing
----------------
Audiobook QA reports are written by humans, often hastily. The parser:
    - Accepts ##, ###, or **bold** issue headers
    - Accepts both "Issue ch05_missing_003" and "ch05_missing_003" header forms
    - Accepts both `Field:` and `**Field:**` styles
    - Recognizes both quote-wrapped and unquoted text values
    - Treats unknown fields as warnings, not errors
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

from _common import (
    DECISIONS, PATCH_STRATEGIES, KNOWN_ISSUE_TYPES,
    RepairIssue, write_json, info, warn,
)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

# Header matches:
#   ## Issue ch05_missing_003
#   ### ch05_missing_003
#   **Issue ch05_missing_003**
_HEADER_RE = re.compile(
    r"^(?:#{1,6}\s+|\*\*)\s*"          # markdown header or bold
    r"(?:issue\s+|finding\s+)?"        # optional "Issue " / "Finding " prefix
    r"([A-Za-z0-9][\w\-]*)"            # the ID
    r"\s*(?:\*\*)?\s*$",
    re.IGNORECASE,
)

# Field line: "Key: value" or "**Key:** value", optionally followed by
# bullet-quote content on the next line.
_FIELD_RE = re.compile(
    r"^\s*(?:\*\*)?([A-Za-z][A-Za-z0-9 _\-]*?)(?:\*\*)?\s*:\s*(.*)$"
)

# Decisions normalize to lower_snake_case
def _norm_decision(s: str) -> str:
    n = re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")
    return n


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")
                       or (s.startswith("“") and s.endswith("”"))
                       or (s.startswith("‘") and s.endswith("’"))):
        return s[1:-1].strip()
    return s


def _parse_float(s: str) -> float:
    """Parse a number, tolerating timestamps like '12:14.22' or '734.22s'."""
    s = s.strip().rstrip("s").rstrip()
    # mm:ss(.ss) form
    if ":" in s:
        try:
            parts = s.split(":")
            total = 0.0
            for p in parts:
                total = total * 60 + float(p)
            return total
        except ValueError:
            return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


# Field-key → setter on RepairIssue. Keys are lowercased with spaces/dashes
# collapsed to underscores before lookup so "Repair Text" / "repair-text" /
# "repair_text" all match.
def _norm_key(k: str) -> str:
    return re.sub(r"[\s\-]+", "_", k.strip().lower())


_FIELD_HANDLERS = {
    "type":                 lambda i, v: setattr(i, "issue_type",
                                                 re.sub(r"[^a-z]+", "_", v.strip().lower()).strip("_") or "unknown"),
    "issue_type":           lambda i, v: setattr(i, "issue_type",
                                                 re.sub(r"[^a-z]+", "_", v.strip().lower()).strip("_") or "unknown"),
    "confidence":           lambda i, v: setattr(i, "placement_confidence", v.strip().lower() or "low"),
    "placement_confidence": lambda i, v: setattr(i, "placement_confidence", v.strip().lower() or "low"),
    "expected_text":        lambda i, v: setattr(i, "expected_text", _strip_quotes(v)),
    "observed_text":        lambda i, v: setattr(i, "observed_text", _strip_quotes(v)),
    "observed_transcript":  lambda i, v: setattr(i, "observed_text", _strip_quotes(v)),
    "missing_text":         lambda i, v: setattr(i, "missing_text", _strip_quotes(v)),
    "expected_text_span":   lambda i, v: setattr(i, "expected_text", _strip_quotes(v)),
    "repair_text":          lambda i, v: setattr(i, "repair_text", _strip_quotes(v)),
    "decision":             lambda i, v: setattr(i, "decision", _norm_decision(v)),
    "patch_strategy":       lambda i, v: setattr(i, "patch_strategy", _norm_decision(v)),
    "strategy":             lambda i, v: setattr(i, "patch_strategy", _norm_decision(v)),
    "approximate_timestamp":lambda i, v: setattr(i, "estimated_timestamp", _parse_float(v)),
    "estimated_timestamp":  lambda i, v: setattr(i, "estimated_timestamp", _parse_float(v)),
    "timestamp":            lambda i, v: setattr(i, "estimated_timestamp", _parse_float(v)),
    "range_start":          lambda i, v: setattr(i, "range_start", _parse_float(v)),
    "range_end":            lambda i, v: setattr(i, "range_end", _parse_float(v)),
    "original_chunk_id":    lambda i, v: setattr(i, "target_chunk_id", v.strip()),
    "target_chunk_id":      lambda i, v: setattr(i, "target_chunk_id", v.strip()),
    "chunk_id":             lambda i, v: setattr(i, "target_chunk_id", v.strip()),
    "original_chunk_file":  lambda i, v: setattr(i, "original_chunk_file", v.strip()),
    "chunk_file":           lambda i, v: setattr(i, "original_chunk_file", v.strip()),
    "repair_audio":         lambda i, v: setattr(i, "repair_audio_path", v.strip()),
    "repair_audio_path":    lambda i, v: setattr(i, "repair_audio_path", v.strip()),
    "manual_audio":         lambda i, v: setattr(i, "repair_audio_path", v.strip()),
    "notes":                lambda i, v: setattr(i, "notes", v.strip()),
    "reason":               lambda i, v: setattr(i, "notes", v.strip()),
}


def parse_report(md_path: Path, chapter_id: str = "") -> list[RepairIssue]:
    """Parse a QA report Markdown file → list of RepairIssue."""
    if not md_path.exists():
        raise FileNotFoundError(f"QA report not found: {md_path}")
    text = md_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    issues: list[RepairIssue] = []
    current: RepairIssue | None = None

    def flush():
        if current is not None:
            _finalize_issue(current)
            issues.append(current)

    for raw in lines:
        # Detect issue header
        header_match = _HEADER_RE.match(raw)
        if header_match:
            issue_id = header_match.group(1)
            # Avoid catching ordinary section headings (e.g. "## Notes")
            if _looks_like_issue_id(issue_id):
                flush()
                current = RepairIssue(
                    issue_id=issue_id,
                    chapter_id=chapter_id or _chapter_id_from_issue_id(issue_id),
                    qa_report_path=str(md_path),
                )
                continue
        if current is None:
            continue
        # Field line?
        field_match = _FIELD_RE.match(raw)
        if not field_match:
            continue
        key = _norm_key(field_match.group(1))
        value = field_match.group(2).strip()
        handler = _FIELD_HANDLERS.get(key)
        if handler:
            try:
                handler(current, value)
            except Exception as e:
                current.add_warning(f"Could not parse field {key!r}: {e}")
        # silently ignore unknown keys; QA reports often include narrative

    flush()
    return issues


def _looks_like_issue_id(s: str) -> bool:
    """Reject obvious section names like 'Notes' or 'Summary'."""
    if "_" not in s and "-" not in s:
        return False
    # require some digit content — issue IDs almost always include numbers
    return any(c.isdigit() for c in s)


def _chapter_id_from_issue_id(issue_id: str) -> str:
    """Best-effort: 'ch05_missing_003' → 'chapter_05'. Falls back to ''. """
    m = re.match(r"(?:ch|chapter)[\-_]?(\d{1,3})", issue_id, re.IGNORECASE)
    if m:
        return f"chapter_{int(m.group(1)):02d}"
    return ""


def _finalize_issue(i: RepairIssue) -> None:
    """Apply post-parse rules and validate."""
    # Decision validation
    if i.decision and i.decision not in DECISIONS:
        i.add_warning(f"Unknown decision {i.decision!r}; treating as needs_review")
        i.decision = "needs_review"
    if not i.decision:
        i.decision = "needs_review"

    # Resolve "Use the missing text" shortcuts
    if i.repair_text:
        rt_norm = i.repair_text.strip().lower()
        if rt_norm in {"use the missing text exactly as shown",
                       "use missing text", "use the missing text"}:
            i.repair_text = i.missing_text or i.expected_text
        elif rt_norm in {"use expected text", "use the expected text"}:
            i.repair_text = i.expected_text

    # If we still don't have any prose for generation, infer from expected/missing
    if i.decision in {"regenerate", "replace", "insert"} and not i.repair_text:
        i.repair_text = i.missing_text or i.expected_text

    # Default patch strategy
    if not i.patch_strategy:
        i.patch_strategy = _default_strategy_for(i)
    if i.patch_strategy and i.patch_strategy not in PATCH_STRATEGIES:
        i.add_warning(f"Unknown patch_strategy {i.patch_strategy!r}; deferring")
        i.decision = "needs_review"

    # Status
    if i.decision == "ignore":
        i.status = "ignored"
    elif i.decision == "needs_review":
        i.status = "needs_review"
    else:
        # Check that we have enough info to act
        if not _has_enough_grounding(i):
            i.add_warning(
                "Insufficient grounding: need chunk_id, explicit timestamp, "
                "or chunk file to place this repair safely."
            )
            i.decision = "needs_review"
            i.status = "needs_review"
        else:
            i.status = "planned"

    if i.decision == "manual" and not i.repair_audio_path:
        i.add_warning("Decision is 'manual' but no repair audio path was given")
        i.decision = "needs_review"
        i.status = "needs_review"


def _default_strategy_for(issue: RepairIssue) -> str:
    t = issue.issue_type
    if t in {"missing_text", "skipped_chunk", "partial_omission", "silence_gap"}:
        return "insert"
    if t in {"truncated_chunk", "clipped_ending"}:
        return "append"
    if t == "clipped_beginning":
        return "prepend"
    if t in {"duplicated_audio", "out_of_order_audio", "hallucinated_wording",
             "severe_mismatch", "bad_pronunciation", "corrupted_audio"}:
        return "replace"
    return "insert"


def _has_enough_grounding(issue: RepairIssue) -> bool:
    if issue.patch_strategy in {"append", "prepend", "rebuild_from_chunks",
                                "chapter_regenerate"}:
        return True  # these don't need a timestamp
    if issue.target_chunk_id or issue.original_chunk_file:
        return True
    if issue.patch_strategy == "replace":
        if issue.range_start == issue.range_start and issue.range_end == issue.range_end:
            return True
        return False
    if issue.patch_strategy == "insert":
        return issue.estimated_timestamp == issue.estimated_timestamp  # NaN check
    return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Parse a QA Markdown report into structured issues.")
    p.add_argument("--qa-report", type=Path, required=True)
    p.add_argument("--chapter-id", default="",
                   help="Override chapter ID (otherwise inferred from issue IDs).")
    p.add_argument("--out", type=Path, default=None,
                   help="Write the parsed issues to this JSON path.")
    args = p.parse_args(argv)

    issues = parse_report(args.qa_report, chapter_id=args.chapter_id)
    info(f"Parsed {len(issues)} issue(s) from {args.qa_report}")
    for i in issues:
        info(f"  {i.issue_id:30s} decision={i.decision:18s} strategy={i.patch_strategy:20s} status={i.status}")
        for w in i.warnings:
            warn(f"    - {w}")

    if args.out:
        write_json(args.out, [i.to_dict() for i in issues])
        info(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
