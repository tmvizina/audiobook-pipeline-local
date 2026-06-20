"""Report aggregation + writers (per-chunk JSON, combined JSON, Markdown summary)."""
from __future__ import annotations

from pathlib import Path
from typing import List

from .models import AudiobookReport, ChunkReport, Issue, ReportSummary
from .utils import write_json


def update_summary(report: AudiobookReport) -> None:
    s = ReportSummary()
    s.chunks_total = len(report.chunks)
    for c in report.chunks:
        if c.status == "passed":
            s.chunks_passed += 1
        elif c.status == "flagged":
            s.chunks_flagged += 1
        else:
            s.chunks_failed += 1
        for iss in c.issues:
            if iss.severity == "critical":
                s.critical_issues += 1
            elif iss.severity == "major":
                s.major_issues += 1
            else:
                s.minor_issues += 1
            if iss.needs_repair:
                s.needs_repair_count += 1
            if iss.needs_human_review:
                s.needs_human_review_count += 1

    # S4: reconciliation guard. Independently recompute the severity totals and
    # assert they equal what we accumulated, so a future change that counts at a
    # different granularity (per-chunk vs per-issue) trips a visible flag instead
    # of silently diverging from the per-chunk data downstream consumers sum.
    recount = {"critical": 0, "major": 0, "minor": 0}
    for c in report.chunks:
        for iss in c.issues:
            sev = iss.severity if iss.severity in recount else "minor"
            recount[sev] += 1
    s.severity_granularity = "per_issue"
    s.reconciled = (
        recount["critical"] == s.critical_issues
        and recount["major"] == s.major_issues
        and recount["minor"] == s.minor_issues
    )
    report.summary = s


def write_chunk_report(out_dir: Path, chunk: ChunkReport) -> Path:
    path = out_dir / "chunks" / f"{chunk.chunk_id}.audit.json"
    write_json(path, chunk.model_dump())
    return path


def write_combined(out_dir: Path, report: AudiobookReport) -> Path:
    path = out_dir / "audiobook_audit_report.json"
    write_json(path, report.model_dump())
    return path


def _clip(text: str, limit: int, *, tail: bool = False) -> str:
    """One-line clip for the summary. tail=True keeps the END of the text
    (used for context_before, where the boundary is at the tail)."""
    text = (text or "").replace("\n", " ").strip()
    if not text:
        return "(empty)"
    if len(text) <= limit:
        return text
    return ("…" + text[-limit:]) if tail else (text[:limit] + "…")


def _issue_line(iss: Issue) -> str:
    flags = []
    if iss.needs_repair:
        flags.append("REPAIR")
    if iss.needs_human_review:
        flags.append("REVIEW")
    if iss.source_tier == "tier2":
        flags.append("TIER2")
    flag_str = f" [{', '.join(flags)}]" if flags else ""

    out = [
        f"- **{iss.severity.upper()}** `{iss.type}` `{iss.issue_id}` "
        f"(conf {iss.confidence:.2f}){flag_str}",
        f"  - action: `{iss.recommended_action}` · "
        f"time: {iss.estimated_start_seconds:.2f}s–{iss.estimated_end_seconds:.2f}s "
        f"(`{iss.timestamp_confidence}`)",
    ]
    if iss.context_before:
        out.append(f"  - context before: {_clip(iss.context_before, 160, tail=True)}")
    out.append(f"  - source: {_clip(iss.source_text, 300)}")
    out.append(f"  - transcript: {_clip(iss.transcript_text, 300)}")
    if iss.context_after:
        out.append(f"  - context after: {_clip(iss.context_after, 160)}")
    if iss.notes:
        out.append(f"  - notes: {iss.notes}")
    if iss.tier2_dissent:
        out.append(f"  - tier2 dissent: {iss.tier2_dissent}")
    return "\n".join(out) + "\n"


def write_markdown_summary(out_dir: Path, report: AudiobookReport) -> Path:
    s = report.summary
    lines: List[str] = []
    lines.append("# Audiobook Audit Summary\n")
    lines.append(f"_Generated: {report.created_at}_\n")
    lines.append("## Settings\n")
    for k, v in report.settings.model_dump().items():
        lines.append(f"- **{k}**: `{v}`")
    lines.append("\n## Totals\n")
    lines.append(f"- Chunks total: **{s.chunks_total}**")
    lines.append(f"- Passed: **{s.chunks_passed}** | Flagged: **{s.chunks_flagged}** | Failed: **{s.chunks_failed}**")
    lines.append(f"- Critical: **{s.critical_issues}** | Major: **{s.major_issues}** | Minor: **{s.minor_issues}** "
                 f"(counted {s.severity_granularity}; reconciled: **{s.reconciled}**)")
    lines.append(f"- Needs repair: **{s.needs_repair_count}** | Needs human review: **{s.needs_human_review_count}**\n")

    lines.append("## Flagged chunks\n")
    flagged = [c for c in report.chunks if c.status != "passed"]
    if not flagged:
        lines.append("_No flagged chunks._\n")
    for c in flagged:
        lines.append(
            f"### `{c.chunk_id}` — status: **{c.status}** "
            f"(similarity {c.overall_similarity:.2f}, duration {c.duration_seconds:.2f}s)\n"
        )
        lines.append(f"- source: `{c.source_file}`")
        lines.append(f"- audio:  `{c.audio_file}`")
        if c.error:
            lines.append(f"- **ERROR**: {c.error}")
        lines.append("")
        for iss in c.issues:
            lines.append(_issue_line(iss))
        lines.append("")

    path = out_dir / "audiobook_audit_summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
