"""Per-chapter markdown report builder.

After a chapter has been through generate → audit → repair → re-audit → stitch,
this module renders the human-facing report the user reads before deciding
whether to launch additional passes.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from _common import ChapterResult, IssueCounts, PassResult


def _fmt_duration(seconds: float) -> str:
    if seconds <= 0:
        return "—"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _fmt_minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds > 0 else "—"


def _row(label: str, counts: IssueCounts, action: str) -> str:
    return f"| {label:<13} | {counts.critical:>4} | {counts.major:>4} | {counts.minor:>4} | {action} |"


def derive_status(result: ChapterResult) -> str:
    """Decide GOOD / NEEDS_REVIEW / FAILED from final state."""
    if result.failure_reason:
        return "FAILED"
    if result.chunk_count and result.chunks_generation_failed / max(1, result.chunk_count) > 0.30:
        return "FAILED"
    if not result.final_mp3_path or not Path(result.final_mp3_path).exists():
        return "FAILED"

    final = result.final_audit or IssueCounts()
    if final.critical == 0 and final.major <= 1:
        return "GOOD"
    if final.critical >= 1 or final.major >= 2:
        return "NEEDS_REVIEW"
    return "GOOD"


def render_chapter_report(result: ChapterResult) -> str:
    """Render the per-chapter markdown report."""
    status = derive_status(result)
    lines: list[str] = []

    lines.append(f"# Chapter {result.chapter_id} — Batch Run Report\n")
    lines.append(f"**Status:** `{status}`")
    lines.append(f"**Batch:** `{result.batch_id}`")
    lines.append(f"**Duration:** {_fmt_minutes(result.duration_seconds)} · "
                 f"**Chunks:** {result.chunk_count} · "
                 f"**Chunks patched:** {result.chunks_patched}")
    lines.append(f"**Elapsed:** {_fmt_duration(result.elapsed_seconds)}  "
                 f"({result.started_at} → {result.ended_at})\n")

    if result.failure_reason:
        lines.append(f"> **Failure:** {result.failure_reason}\n")

    # ------------------------------------------------------------------
    # Issue trajectory
    # ------------------------------------------------------------------
    lines.append("## Issue trajectory\n")
    lines.append("| Pass          | Crit | Maj  | Min  | Action            |")
    lines.append("|---------------|-----:|-----:|-----:|-------------------|")

    for p in result.passes:
        if p.pass_idx == 0:
            label = "Initial audit"
            action = f"{p.actionable_decisions} actionable, {p.deferred_decisions} deferred"
        else:
            label = f"After P{p.pass_idx}"
            grade_str = ", ".join(f"{g}={n}" for g, n in sorted(p.repair_grades.items())) or "—"
            action = (f"{p.repairs_succeeded}/{p.repairs_attempted} patched "
                      f"({grade_str})")
        lines.append(_row(label, p.audit_counts, action))

    if result.final_audit is not None:
        lines.append(_row("Final", result.final_audit, "done"))

    lines.append("")

    # ------------------------------------------------------------------
    # Auto-repairs by grade (aggregated across all passes)
    # ------------------------------------------------------------------
    grade_totals: dict[str, int] = {}
    total_attempted = 0
    total_succeeded = 0
    for p in result.passes:
        for g, n in p.repair_grades.items():
            grade_totals[g] = grade_totals.get(g, 0) + n
        total_attempted += p.repairs_attempted
        total_succeeded += p.repairs_succeeded

    lines.append("## Auto-repairs by grade\n")
    if grade_totals:
        grade_order = ["A", "B", "C", "D", "F", "Manual Review", "patched_unvalidated"]
        parts = []
        for g in grade_order:
            if g in grade_totals:
                parts.append(f"{g}: {grade_totals[g]}")
        for g, n in grade_totals.items():
            if g not in grade_order:
                parts.append(f"{g}: {n}")
        lines.append(" · ".join(parts))
    else:
        lines.append("_No repairs attempted._")
    lines.append(f"\n**Totals:** {total_succeeded}/{total_attempted} repair attempts patched\n")

    # ------------------------------------------------------------------
    # Deferred / remaining issues
    # ------------------------------------------------------------------
    lines.append("## Remaining issues (deferred to human listen)\n")
    if result.deferred_issues:
        for d in result.deferred_issues[:50]:
            conf = d.get("confidence")
            conf_s = f", conf {conf:.2f}" if isinstance(conf, (int, float)) else ""
            lines.append(
                f"- `{d.get('chunk_id')}` `{d.get('issue_id')}` "
                f"{d.get('issue_type')}{conf_s} — {d.get('notes', '')}"
            )
        if len(result.deferred_issues) > 50:
            lines.append(f"- _… and {len(result.deferred_issues) - 50} more._")
    else:
        lines.append("_None._")
    lines.append("")

    # ------------------------------------------------------------------
    # Generation summary
    # ------------------------------------------------------------------
    lines.append("## Generation\n")
    lines.append(f"- Chunks generated this run: {result.chunks_generated}")
    if result.chunks_generation_failed:
        lines.append(f"- Generation failures: **{result.chunks_generation_failed}**")
    if result.final_mp3_path:
        lines.append(f"- Final MP3: `{result.final_mp3_path}`")
    lines.append("")

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------
    lines.append("## Recommendation\n")
    lines.append(_recommend(result, status))

    lines.append("\n---")
    lines.append(f"*Generated by audiobook-batch-pipeline at {result.ended_at}*")

    return "\n".join(lines) + "\n"


def _recommend(result: ChapterResult, status: str) -> str:
    final = result.final_audit or IssueCounts()
    if status == "FAILED":
        return ("Chapter run failed. Inspect `run_log.json` for the failure point. "
                "Most likely re-run this chapter individually with `--force` after "
                "fixing the underlying issue.")
    if status == "NEEDS_REVIEW":
        return (
            f"Chapter has {final.critical} critical and {final.major} major issue(s) "
            "remaining after two repair passes. Recommend a manual listen on the "
            "deferred issues above, then either (a) accept and ship, (b) launch a "
            "third repair pass with a tighter threshold, or (c) re-run the chapter "
            "from scratch with `--force` (different generation may avoid the same "
            "TTS quirks)."
        )
    # GOOD
    deferred_n = len(result.deferred_issues)
    if deferred_n == 0:
        return "Clean run. Ship as-is."
    return (f"Ship as-is. {deferred_n} minor issue(s) remain — all deferred to your "
            "ear because they're below the auto-repair confidence threshold. Skim "
            "the deferred list above; most will be cadence loss, not actual defects.")


# ---------------------------------------------------------------------------
# Batch summary
# ---------------------------------------------------------------------------

def render_batch_summary(chapters: list[ChapterResult], batch_id: str) -> str:
    """Render a short summary of all chapters in the batch."""
    lines: list[str] = []
    lines.append(f"# Batch {batch_id} — Summary\n")
    lines.append(f"Chapters in batch: {len(chapters)}\n")
    lines.append("| Chapter | Status | Crit | Maj | Min | Patched | Duration |")
    lines.append("|---------|--------|-----:|----:|----:|--------:|---------:|")
    for r in chapters:
        status = derive_status(r)
        final = r.final_audit or IssueCounts()
        lines.append(
            f"| {r.chapter_id} | `{status}` | {final.critical} | {final.major} | "
            f"{final.minor} | {r.chunks_patched}/{r.chunk_count} | "
            f"{_fmt_minutes(r.duration_seconds)} |"
        )

    needs = [r.chapter_id for r in chapters if derive_status(r) == "NEEDS_REVIEW"]
    failed = [r.chapter_id for r in chapters if derive_status(r) == "FAILED"]
    good = [r.chapter_id for r in chapters if derive_status(r) == "GOOD"]

    lines.append("")
    lines.append(f"- GOOD: {len(good)} {good}")
    lines.append(f"- NEEDS_REVIEW: {len(needs)} {needs}")
    lines.append(f"- FAILED: {len(failed)} {failed}")
    lines.append("")
    lines.append("**Per-chapter reports:**")
    for r in chapters:
        rpt = Path(r.final_mp3_path).parent / f"{r.chapter_id}_run_report.md" if r.final_mp3_path else None
        if rpt:
            lines.append(f"- `{rpt}`")
    return "\n".join(lines) + "\n"
