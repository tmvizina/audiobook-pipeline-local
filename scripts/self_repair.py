#!/usr/bin/env python3
"""
self_repair.py — run the LOCAL self-repair loop on already-generated chapters.

This is the repo's first-class entry point for "fix the audio I already have,
locally, no cloud." It wraps the audiobook-batch-pipeline orchestrator
(`skills/audiobook-batch-pipeline/scripts/batch_pipeline.py`) and drives, per
chapter:

    audit (Whisper vs source)  →  auto-triage defects  →  repair
    (regenerate + splice the bad spans via Speechify)  →  RE-audit  →
    repair again (up to --passes)  →  re-stitch

Existing good audio is REUSED — chapters that already have generation are audited
and repaired in place; nothing is regenerated wholesale. (For first-time
generation of a chapter, use the batch pipeline directly with generation enabled.)
The heavier, more expensive GPU/pod refinement is a different repo entirely
(cloud-audiobook-repairer); this loop is the cheap local one.

MODES (safety first):
    (default)     GATED — audits and writes the deterministic repair plan
                  (triage decisions + dry-run patch ops) for you to INSPECT.
                  Patches nothing.
    --apply       apply repairs automatically (batch_pipeline --auto-apply).
    --autonomous  fully autonomous — patch every flagged sentence (strict triage),
                  self-verify via A–F grading, and escalate only judge-vetoed or
                  grade-D/F repairs (batch_pipeline --autonomous).

Examples:
    # 1) audit + plan the repair for two chapters, change nothing (inspect first)
    python scripts/self_repair.py --prep-root ../path/to/audiobook-prep/book-1 \
        --chapters ch08,ch09

    # 2) apply the repairs, 2 audit→repair passes, then re-stitch
    python scripts/self_repair.py --prep-root ../path/to/audiobook-prep/book-1 \
        --chapters ch08,ch09 --apply --passes 2

    # 3) unattended self-repair of the next unprocessed chapters
    python scripts/self_repair.py --prep-root ../path/to/audiobook-prep/book-1 \
        --autonomous --whisper-model large-v3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BATCH = REPO_ROOT / "skills" / "audiobook-batch-pipeline" / "scripts" / "batch_pipeline.py"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep-root", required=True,
                    help="audiobook-prep dir for the book (holds chunks/, chunk_manifest.json, _gen/)")
    ap.add_argument("--chapters", default=None,
                    help="comma-separated chapter IDs to repair (e.g. ch08,ch09). "
                         "Omit to let the orchestrator pick the next unprocessed chapters.")
    ap.add_argument("--passes", type=int, default=2,
                    help="audit→repair passes per chapter (default 2)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true",
                      help="apply repairs automatically (default is a GATED plan-only run)")
    mode.add_argument("--autonomous", action="store_true",
                      help="fully autonomous patch + self-verify (strict triage)")
    ap.add_argument("--whisper-model", default=None, help="Whisper model for audit/validation (e.g. large-v3)")
    ap.add_argument("--voice", default=None, help="Speechify voice for regenerated spans")
    ap.add_argument("--no-stitch", action="store_true", help="skip the final re-stitch")
    ap.add_argument("--dry-run", action="store_true", help="pass --dry-run to the orchestrator (plan only)")
    ap.add_argument("extra", nargs=argparse.REMAINDER,
                    help="extra args forwarded verbatim to batch_pipeline.py (after a --)")
    args = ap.parse_args()

    if not BATCH.is_file():
        sys.exit(f"Could not find the orchestrator at {BATCH}\n"
                 f"Is the audiobook-batch-pipeline skill present under skills/?")

    cmd = [sys.executable, str(BATCH), "--prep-root", args.prep_root,
           "--max-repair-passes", str(args.passes)]
    if args.chapters:
        cmd += ["--chapters", args.chapters]
    if args.apply:
        cmd += ["--auto-apply"]
    if args.autonomous:
        cmd += ["--autonomous"]
    if args.whisper_model:
        cmd += ["--whisper-model", args.whisper_model]
    if args.voice:
        cmd += ["--voice", args.voice]
    if args.no_stitch:
        cmd += ["--no-stitch"]
    if args.dry_run:
        cmd += ["--dry-run"]
    extra = [a for a in args.extra if a != "--"]
    cmd += extra

    if not (args.apply or args.autonomous):
        print("[self_repair] GATED run — audits + writes the repair plan; patches nothing.")
        print("[self_repair] Re-run with --apply (or --autonomous) to patch the audio.\n")
    print("[self_repair] ->", " ".join(cmd), "\n")
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
