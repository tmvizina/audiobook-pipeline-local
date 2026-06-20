#!/usr/bin/env python3
"""autopatch_chapter.py — repair stage of the per-chapter audit→repair flow.

This is the /audiobook-audio-repair-executor skill applied autonomously over a
whole chapter. It is the permanent, parameterized successor to the throwaway
``.tmp_repair_execute.py`` driver: it reads a finished audiobook-audit report,
auto-triages every finding (strict by default), and runs the repair executor on
each chunk that has actionable flags — completing all *automatically* decidable
repairs and leaving the rest for a human.

It does NOT run the audit. Run /audiobook-audit first (the slash command does),
then point this at the audit report it produced.

Targets default to the simba-3.0 project:
    prep-root  = audiobook-prep/book-1-simba-3.0
    gen-root   = <prep-root>/_gen            (chapter audio: <gen-root>/<ch>/<cid>.mp3)
    audit dir  = <prep-root>/reports/<ch>_audit

Outputs (next to the audit report, so the whole pass lives in one folder):
    <audit-dir>/repairs/<cid>/            per-chunk QA report + executor artifacts
    <audit-dir>/<ch>_repair_report.json   collated machine-readable report
    <audit-dir>/<ch>_repair_report.md     collated human-readable report

Accepted repairs are also promoted back into the chapter's _gen folder, versioned
beside the original:
    <gen-root>/<ch>/<cid>_repaired_v<NNN>.mp3   (judge-approved + grade A–C only)
The original <cid>.mp3 is never touched — a later promote/stitch step picks the
winner. Only repairs the LLM judge approved AND graded A–C are promoted; the judge
(pre-patch veto + post-patch doubling/still-missing verdict) already caps a
worse-or-still-missing repair to F + needs-human-listen, so grade-D/F or
needs-listen repairs stay in repairs/ only and are surfaced for a human.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Repo root is four levels up: tools/audiobook-audio-repair-executor/scripts/<this>
REPO_ROOT = Path(__file__).resolve().parents[3]
BATCH_SCRIPTS = REPO_ROOT / "tools" / "audiobook-batch-pipeline" / "scripts"
REPAIR_SCRIPT = (
    REPO_ROOT / "tools" / "audiobook-audio-repair-executor" / "scripts" / "repair_executor.py"
)
DEFAULT_PREP_ROOT = REPO_ROOT / "audiobook-prep" / "book-1-simba-3.0"
DEFAULT_SPEECHIFY_CONFIG = REPO_ROOT / "audiobook-prep" / "book-1" / "speechify_config.json"

# auto_triage (and its _common.TriageDecision) live with the batch pipeline.
sys.path.insert(0, str(BATCH_SCRIPTS))
import auto_triage as at  # noqa: E402

GRADE_ORDER = ["A", "B", "C", "D", "F", "Manual Review", "ungraded"]

# A repair is promoted into _gen only if the judge approved it and it graded A–C.
# The post-patch judge already caps a worse-than-original or still-missing repair
# to F + needs_human_listen (or downgrades to C), so this set == "judge-approved".
PROMOTABLE_GRADES = {"A", "B", "C"}


def _chunk_promotable(rows: list[dict]) -> bool:
    """True iff every repair on this chunk is judge-approved and graded A–C.

    A chunk with any errored, needs-human-listen, or D/F/ungraded op is left in
    repairs/ for a human and NOT promoted into _gen.
    """
    if not rows:
        return False
    for r in rows:
        if r.get("error") or r.get("needs_human_listen"):
            return False
        if (r.get("grade") or "ungraded") not in PROMOTABLE_GRADES:
            return False
    return True


def _promote_to_gen(patched_wav: Path, dest_mp3: Path) -> bool:
    """Transcode an accepted patched WAV to a real MP3 beside the original in _gen.

    Writes <gen_dir>/<cid>_repaired.mp3 next to the untouched <cid>.mp3. Returns
    False (leaving nothing behind) if ffmpeg is unavailable or the encode fails.
    Re-encodes with libmp3lame (the patched file is a real WAV) rather than -c copy.
    """
    if not shutil.which("ffmpeg"):
        return False
    dest_mp3.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(patched_wav),
             "-c:a", "libmp3lame", "-q:a", "2", str(dest_mp3)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        return res.returncode == 0
    except Exception:  # noqa: BLE001 — any ffmpeg failure leaves the repair in repairs/ only
        return False


def _venv_python() -> str:
    """Prefer the repo venv interpreter; fall back to the current one."""
    cand = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if cand.exists():
        return str(cand)
    cand = REPO_ROOT / ".venv" / "bin" / "python"
    if cand.exists():
        return str(cand)
    return sys.executable


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="autopatch_chapter.py",
        description="Autonomously repair every auto-decidable flag in a chapter's audit report.",
    )
    p.add_argument("--chapter", required=True,
                   help="Chapter id matching the _gen subfolder, e.g. ch00, ch07_5, ch19_6.")
    p.add_argument("--prep-root", type=Path, default=DEFAULT_PREP_ROOT,
                   help=f"Project root (manifest + chunks). Default: {DEFAULT_PREP_ROOT}")
    p.add_argument("--gen-root", type=Path, default=None,
                   help="Root of generated chapter audio. Default: <prep-root>/_gen")
    p.add_argument("--audit-report", type=Path, default=None,
                   help="Audit report JSON. Default: <prep-root>/reports/<ch>_audit/"
                        "audiobook_audit_report.json")
    p.add_argument("--out", type=Path, default=None,
                   help="Repairs output dir. Default: <audit-dir>/repairs")
    p.add_argument("--triage", choices=("conservative", "aggressive", "strict"), default="strict",
                   help="Triage strictness (default strict: patch every flagged sentence with "
                        "a measured span via replace_span; judge vetoes already-present lines).")
    p.add_argument("--speechify-config", type=Path, default=DEFAULT_SPEECHIFY_CONFIG)
    p.add_argument("--model", default="simba-3.0", help="Speechify model for regenerated passages.")
    p.add_argument("--voice", default="john-rhys-davies", help="Speechify voice id.")
    p.add_argument("--whisper-model", default="large-v3", help="Whisper model for repair validation.")
    p.add_argument("--judge-backend", default="claude-cli",
                   choices=("auto", "claude-cli", "anthropic", "off"))
    p.add_argument("--judge-model", default="sonnet")
    p.add_argument("--chunks", default=None,
                   help="Comma-separated chunk ids to limit to (default: all actionable).")
    p.add_argument("--dry-run", action="store_true",
                   help="Build per-chunk QA reports + repair plans, but do NOT patch audio "
                        "or call Speechify (passes --dry-run to the repair executor).")
    p.add_argument("--no-paragraph-coalesce", action="store_true",
                   help="Forward --no-paragraph-coalesce to the executor (legacy per-sentence "
                        "repair). Paragraph-coalesce is ON in the executor by default.")
    return p.parse_args(argv)


def resolve_paths(args: argparse.Namespace):
    prep = args.prep_root.resolve()
    gen_root = (args.gen_root or (prep / "_gen")).resolve()
    audit_report = (
        args.audit_report
        or (prep / "reports" / f"{args.chapter}_audit" / "audiobook_audit_report.json")
    ).resolve()
    out = (args.out or (audit_report.parent / "repairs")).resolve()
    return prep, gen_root, audit_report, out


def collate_grades(chunk_dir: Path):
    """Read every repair_report.json under a chunk's executor output."""
    rows = []
    for rep in glob.glob(str(chunk_dir / "reports" / "*repair_report.json")):
        try:
            d = json.loads(Path(rep).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            rows.append({"issue_id": None, "error": f"unreadable report: {e}"})
            continue
        for it in (d.get("issues") or d.get("repairs") or []):
            rows.append({
                "issue_id": it.get("issue_id"),
                "issue_type": it.get("issue_type"),
                "decision": it.get("decision"),
                "patch_strategy": it.get("patch_strategy"),
                "status": it.get("status"),
                "grade": it.get("post_repair_grade") or it.get("grade") or "ungraded",
                "llm_verdict": it.get("llm_verdict"),
                "needs_human_listen": bool(it.get("needs_human_listen")),
                "error": it.get("error"),
            })
    return rows


def render_markdown(report: dict) -> str:
    t = report["totals"]
    lines = []
    lines.append(f"# Repair report — {report['chapter']}")
    lines.append("")
    lines.append(f"_Generated {report['generated_at']} · triage={report['triage']} · "
                 f"mode={'DRY-RUN' if report['dry_run'] else 'EXECUTE'}_")
    lines.append("")
    lines.append(f"- Audit report: `{report['audit_report']}`")
    lines.append(f"- Chunk audio: `{report['gen_dir']}`")
    lines.append("")
    lines.append("## Totals")
    lines.append("")
    lines.append(f"- Chunks audited: **{t['chunks_audited']}**")
    lines.append(f"- Chunks with actionable flags: **{t['chunks_with_actionable']}**")
    lines.append(f"- Repairs attempted: **{t['repairs_attempted']}**")
    if t["deferred_chunks"]:
        lines.append(f"- Chunks flagged but deferred to human (no auto-action): "
                     f"**{len(t['deferred_chunks'])}** "
                     f"({', '.join(t['deferred_chunks'])})")
    grade_bits = [f"{g}: {c}" for g, c in t["grades"].items() if c]
    lines.append(f"- Grades: {', '.join(grade_bits) if grade_bits else '—'}")
    if t.get("promoted_to_gen"):
        lines.append(f"- ✅ Promoted into _gen (versioned `<cid>_repaired_v<NNN>.mp3`): "
                     f"**{len(t['promoted_to_gen'])}** "
                     f"({', '.join(t['promoted_to_gen'])})")
    if t["needs_human_listen"]:
        lines.append(f"- ⚠️ Needs human listen: **{len(t['needs_human_listen'])}** "
                     f"({', '.join(t['needs_human_listen'])})")
    lines.append("")
    lines.append("## Per-repair results")
    lines.append("")
    lines.append("| Issue | Type | Decision | Grade | Verdict | Listen? | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for ch in report["chunks"]:
        for r in ch["repairs"]:
            lines.append(
                f"| {r.get('issue_id') or '?'} | {r.get('issue_type') or ''} | "
                f"{r.get('decision') or ''} | {r.get('grade') or ''} | "
                f"{r.get('llm_verdict') or ''} | "
                f"{'yes' if r.get('needs_human_listen') else ''} | "
                f"{r.get('status') or ''}{(' — ' + r['error']) if r.get('error') else ''} |"
            )
    if t["repairs_attempted"] == 0:
        lines.append("")
        lines.append("_No actionable repairs — audit was clean or every flag deferred to a human._")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    args = parse_args(argv)
    prep, gen_root, audit_report, out = resolve_paths(args)

    if not REPAIR_SCRIPT.exists():
        print(f"ERROR: repair executor not found at {REPAIR_SCRIPT}", file=sys.stderr)
        return 2
    if not audit_report.exists():
        print(f"ERROR: audit report not found at {audit_report}\n"
              f"       Run /audiobook-audit on {args.chapter} first.", file=sys.stderr)
        return 2

    gen_dir = gen_root / args.chapter
    chunks_dir = prep / "chunks"
    manifest = prep / "chunk_manifest.json"
    py = _venv_python()
    only = {c.strip() for c in args.chunks.split(",")} if args.chunks else None

    audit = json.loads(audit_report.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)

    chunks_audited = 0
    chunks_with_actionable = 0
    repairs_attempted = 0
    deferred_chunks = []
    grade_counts = {g: 0 for g in GRADE_ORDER}
    needs_listen = []
    promoted_chunks = []
    chunk_results = []

    for c in audit.get("chunks", []):
        cid = c.get("chunk_id")
        issues = c.get("issues") or []
        chunks_audited += 1
        if not issues:
            continue
        decisions = [at.triage_issue(i, cid, aggressiveness=args.triage) for i in issues]
        actionable = [d for d in decisions if d.is_actionable()]
        if not actionable:
            deferred_chunks.append(cid)
            continue
        if only and cid not in only:
            continue

        md = at.build_qa_report_md(cid, gen_dir / f"{cid}.mp3", decisions,
                                   {i["issue_id"]: i for i in issues})
        if not md.strip():
            deferred_chunks.append(cid)
            continue

        chunks_with_actionable += 1
        cdir = out / cid
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "qa_report.md").write_text(md, encoding="utf-8")

        cmd = [
            py, str(REPAIR_SCRIPT),
            "--manifest", str(manifest),
            "--qa-report", str(cdir / "qa_report.md"),
            "--source-text", str(chunks_dir / f"{cid}.txt"),
            "--audio", str(gen_dir / f"{cid}.mp3"),
            "--out", str(cdir),
            "--chapter-id", cid,
            "--speechify-config", str(args.speechify_config),
            "--model", args.model, "--voice", args.voice,
            "--whisper-model", args.whisper_model,
            "--judge-backend", args.judge_backend, "--judge-model", args.judge_model,
            "--dry-run" if args.dry_run else "--execute",
        ]
        if args.no_paragraph_coalesce:
            cmd.append("--no-paragraph-coalesce")
        print(f"\n=== {'PLAN' if args.dry_run else 'EXECUTE'} {cid} "
              f"({len(actionable)} op(s)) ===", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        tail = "\n".join(
            l for l in (p.stdout or "").splitlines()
            if any(k in l for k in ("generated", "Patched", "judge", "rejected",
                                    "Aligning", "queue", "plan"))
        )
        print("rc:", p.returncode)
        if tail:
            print(tail)
        if p.returncode != 0:
            print("STDERR:", (p.stderr or "")[-800:], file=sys.stderr)

        rows = collate_grades(cdir)
        for r in rows:
            repairs_attempted += 1
            g = r.get("grade") or "ungraded"
            grade_counts[g] = grade_counts.get(g, 0) + 1
            if r.get("needs_human_listen"):
                needs_listen.append(r.get("issue_id") or cid)

        # Promote an accepted repair back into _gen, versioned beside the original.
        # Gate: judge-approved + grade A–C for every op on the chunk (see
        # _chunk_promotable). The original <cid>.mp3 is never touched.
        promoted = None
        if not args.dry_run and _chunk_promotable(rows):
            patched = sorted((cdir / "patched").glob(f"{cid}_repaired_v*.wav"))
            if patched:
                # Keep the WAV's version in the promoted name (e.g.
                # ch00_0025_repaired_v001.mp3) so assembly can pick the highest.
                dest = gen_dir / f"{patched[-1].stem}.mp3"
                if _promote_to_gen(patched[-1], dest):
                    promoted = str(dest)
                    promoted_chunks.append(cid)
                    print(f"  [promote] {cid}: accepted repair -> _gen/{args.chapter}/{dest.name} "
                          f"(beside original)")
                else:
                    print(f"  [promote] {cid}: ffmpeg promotion failed — repair kept in repairs/ only")

        chunk_results.append({"chunk_id": cid, "ops": len(actionable),
                              "executor_rc": p.returncode, "promoted_to_gen": promoted,
                              "repairs": rows})

    report = {
        "chapter": args.chapter,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "triage": args.triage,
        "dry_run": args.dry_run,
        "prep_root": str(prep),
        "gen_dir": str(gen_dir),
        "audit_report": str(audit_report),
        "totals": {
            "chunks_audited": chunks_audited,
            "chunks_with_actionable": chunks_with_actionable,
            "repairs_attempted": repairs_attempted,
            "deferred_chunks": deferred_chunks,
            "grades": {g: grade_counts.get(g, 0) for g in GRADE_ORDER},
            "needs_human_listen": needs_listen,
            "promoted_to_gen": promoted_chunks,
        },
        "chunks": chunk_results,
    }

    json_path = audit_report.parent / f"{args.chapter}_repair_report.json"
    md_path = audit_report.parent / f"{args.chapter}_repair_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print("\n========== CHAPTER REPAIR SUMMARY ==========")
    print(f"{args.chapter}: {chunks_with_actionable} chunk(s) repaired, "
          f"{repairs_attempted} repair(s); "
          f"grades " + ", ".join(f"{g}={grade_counts[g]}" for g in GRADE_ORDER if grade_counts[g]))
    if promoted_chunks:
        print(f"PROMOTED INTO _gen (versioned <cid>_repaired.mp3): {', '.join(promoted_chunks)}")
    if needs_listen:
        print(f"NEEDS HUMAN LISTEN: {', '.join(needs_listen)}")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
