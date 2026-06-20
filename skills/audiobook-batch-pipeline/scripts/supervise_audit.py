#!/usr/bin/env python3
"""Supervisor: drive the batch pipeline to completion across native crashes.

The audit phase can die with a silent native crash (ctranslate2/CUDA segfault)
that no Python try/except can catch — the whole process exits abnormally. The
batch pipeline records each finished chapter in a resume ledger
(<prep_root>/audit_state.json), so a fresh run skips done chapters and advances.

This supervisor loops the pipeline: each iteration it runs ONLY the chapters not
yet in the ledger, and on any abnormal exit it waits a beat and relaunches —
until every requested chapter is done or a restart cap is hit. So even a pipeline
that crashes every few chapters still finishes the book unattended.

Usage:
    python supervise_audit.py --prep-root audiobook-prep/book-1 \
        --autonomous --max-repair-passes 1 --single-pass-audit --gen-concurrency 5

Supervisor-owned flags: --prep-root, --chapters (default: all in the manifest),
--max-restarts, --cooldown. Everything else is passed through to batch_pipeline.py.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

_DONE = {"good", "needs_review", "skipped", "awaiting_inspection", "generated"}
_BATCH = str(Path(__file__).resolve().parent / "batch_pipeline.py")
# Default prep root: current production prep (simba-3.0). Override with --prep-root.
_DEFAULT_PREP_ROOT = Path(__file__).resolve().parent.parent.parent.parent / "audiobook-prep" / "book-1-simba-3.0"


def _load_done(prep_root: Path) -> set:
    p = prep_root / "audit_state.json"
    if not p.exists():
        return set()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return set()
    return {k for k, v in d.get("chapters", {}).items() if v.get("status") in _DONE}


def _all_chapters(prep_root: Path) -> list:
    m = json.loads((prep_root / "chunk_manifest.json").read_text(encoding="utf-8"))
    seen: list = []
    for c in m["chunks"]:
        s = c["source_file_id"]
        if s not in seen:
            seen.append(s)
    return seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--prep-root", default=_DEFAULT_PREP_ROOT, type=Path)
    ap.add_argument("--chapters", default=None,
                    help="Comma list to process; default = every chapter in the manifest.")
    ap.add_argument("--max-restarts", type=int, default=25)
    ap.add_argument("--cooldown", type=float, default=8.0,
                    help="Seconds to wait after a crash before relaunching.")
    args, passthrough = ap.parse_known_args(argv)

    prep = args.prep_root
    chapters = args.chapters.split(",") if args.chapters else _all_chapters(prep)

    for attempt in range(1, args.max_restarts + 1):
        done = _load_done(prep)
        todo = [c for c in chapters if c not in done]
        if not todo:
            print(f"[supervisor] all {len(chapters)} chapter(s) done — finished.", flush=True)
            return 0
        print(f"[supervisor] attempt {attempt}/{args.max_restarts}: "
              f"{len(done)} done, {len(todo)} to go: {todo[:6]}{'…' if len(todo) > 6 else ''}",
              flush=True)
        cmd = [sys.executable, _BATCH, "--prep-root", str(prep),
               "--chapters", ",".join(todo)] + passthrough
        print("[supervisor] launch: " + " ".join(cmd), flush=True)
        try:
            rc = subprocess.run(cmd).returncode
        except KeyboardInterrupt:
            print("[supervisor] interrupted by user — stopping.", flush=True)
            return 130
        print(f"[supervisor] batch exited rc={rc}", flush=True)
        if rc == 0:
            continue  # clean exit; loop re-checks the ledger and likely finishes
        # Abnormal exit (incl. native crash). Make sure SOME progress happened to
        # avoid a tight crash loop on a chapter that always dies.
        new_done = _load_done(prep)
        if new_done == done and attempt > 2:
            stuck = [c for c in chapters if c not in new_done]
            print(f"[supervisor] no progress across restarts — the next chapter may "
                  f"crash deterministically. Stuck before: {stuck[:3]}. "
                  f"Cooling down {args.cooldown*3:.0f}s and retrying once more.", flush=True)
            time.sleep(args.cooldown * 3)
        else:
            time.sleep(args.cooldown)

    done = _load_done(prep)
    todo = [c for c in chapters if c not in done]
    print(f"[supervisor] hit max restarts ({args.max_restarts}); "
          f"{len(todo)} chapter(s) still pending: {todo}", flush=True)
    return 2 if todo else 0


if __name__ == "__main__":
    raise SystemExit(main())
