#!/usr/bin/env python3
"""Partition a batch's chunks across machines for the two-machine transcription flow.

Splits chunk audio into per-machine shards weighted by throughput (the 3080 Ti PC
is much faster at large-v3 than the Mac, so it gets the lion's share), writes a
shard file per machine + a manifest, and prints copy-paste git+run instructions.

Balancing: longest-processing-time-first greedy on audio duration, with each
machine's load scaled by its weight, so the machines finish at roughly the same
wall-clock time given their relative speed.

The git round-trip:
    1. Generate all first-pass audio, commit, push.
    2. `git pull` on both machines.
    3. Run this once → shard_<machine>.json + transcription_manifest.json (commit them).
    4. On each machine: pull, run transcribe_worker.py on its shard, commit+push
       the resulting transcripts/.
    5. `git pull` on the audit machine, then audit with --transcripts-dir transcripts/.

Usage:
    python split_shards.py --audio-dir /path/prep/audio/chunks \
        --rel-to /path/prep --out /path/prep/transcription \
        --machines pc:0.8,mac:0.2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}


def _locate(name: str) -> Path:
    """Find a companion script either as a sibling (the repo-bundle layout, where
    transcribe_worker.py / audit_audiobook.py sit next to this file) or in the
    audiobook-audit skill (the installed-skills layout). Lets the same file work
    both places, so the PC can run it straight from the pulled repo."""
    sibling = Path(__file__).resolve().parent / name
    if sibling.exists():
        return sibling
    return Path(__file__).resolve().parent.parent.parent / "audiobook-audit" / name


WORKER = _locate("transcribe_worker.py")
AUDIT = _locate("audit_audiobook.py")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ffprobe_duration(path: Path) -> float:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True,
        )
        return float(res.stdout.strip() or 0.0)
    except (ValueError, FileNotFoundError):
        return 0.0


def parse_machines(spec: str) -> List[Tuple[str, float]]:
    """'pc:0.8,mac:0.2' -> [('pc',0.8),('mac',0.2)] (weights normalized)."""
    out: List[Tuple[str, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, w = part.split(":", 1)
            out.append((name.strip(), float(w)))
        else:
            out.append((part, 1.0))
    total = sum(w for _, w in out) or 1.0
    return [(n, w / total) for n, w in out]


@dataclass
class Machine:
    name: str
    weight: float
    chunks: List[Tuple[str, str]] = field(default_factory=list)  # (chunk_id, rel_audio_path)
    seconds: float = 0.0

    @property
    def load(self) -> float:
        # Weighted load: seconds already assigned divided by this machine's
        # share. The machine with the lowest weighted load gets the next chunk.
        return self.seconds / self.weight if self.weight > 0 else float("inf")


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Split chunk audio into per-machine transcription shards.")
    p.add_argument("--audio-dir", type=Path, required=True, help="Directory of chunk audio files.")
    p.add_argument("--out", type=Path, default=None,
                   help="Output dir for shard files + manifest (default: <audio-dir>/../transcription).")
    p.add_argument("--rel-to", type=Path, default=None,
                   help="Make audio paths relative to this root so both machines resolve them "
                        "identically after a git pull (default: the audio-dir's parent).")
    p.add_argument("--machines", default="pc:0.8,mac:0.2",
                   help="Comma list name:weight; weight is relative throughput (default pc:0.8,mac:0.2).")
    p.add_argument("--model", default="large-v3", help="Whisper model the workers should use.")
    args = p.parse_args(argv)

    if not args.audio_dir.is_dir():
        print(f"ERROR: --audio-dir not found: {args.audio_dir}", file=sys.stderr)
        return 2
    rel_to = (args.rel_to or args.audio_dir.parent).resolve()
    out_dir = (args.out or (args.audio_dir.parent / "transcription")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    machines = [Machine(n, w) for n, w in parse_machines(args.machines)]

    audio_files = sorted(
        [p for p in args.audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS]
    )
    if not audio_files:
        print(f"ERROR: no audio files in {args.audio_dir}", file=sys.stderr)
        return 2

    # Probe durations, then assign longest-first to the least-loaded machine.
    items = sorted(
        ((p.stem, p, ffprobe_duration(p)) for p in audio_files),
        key=lambda t: t[2], reverse=True,
    )
    assignments: Dict[str, str] = {}
    for cid, path, dur in items:
        m = min(machines, key=lambda x: x.load)
        try:
            rel = os.path.relpath(path.resolve(), rel_to)
        except ValueError:
            rel = str(path.resolve())
        m.chunks.append((cid, rel))
        m.seconds += dur
        assignments[cid] = m.name

    total_seconds = sum(m.seconds for m in machines)
    total_chunks = sum(len(m.chunks) for m in machines)

    # Write per-machine shards.
    for m in machines:
        shard = {
            "machine": m.name,
            "model": args.model,
            "chunks": [{"chunk_id": c, "audio_path": ap} for c, ap in m.chunks],
        }
        (out_dir / f"shard_{m.name}.json").write_text(
            json.dumps(shard, indent=2), encoding="utf-8")

    manifest = {
        "created_at": now_iso(),
        "model": args.model,
        "rel_to": str(rel_to),
        "total_chunks": total_chunks,
        "total_seconds": round(total_seconds, 1),
        "machines": [
            {"name": m.name, "weight": round(m.weight, 3),
             "chunks": len(m.chunks), "seconds": round(m.seconds, 1),
             "share": round(m.seconds / total_seconds, 3) if total_seconds else 0.0}
            for m in machines
        ],
        "assignments": assignments,
    }
    (out_dir / "transcription_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    # Human summary + copy-paste instructions.
    print(f"\nSplit {total_chunks} chunks ({total_seconds/60:.1f} min audio) across {len(machines)} machine(s):")
    for m in machines:
        share = (m.seconds / total_seconds * 100) if total_seconds else 0.0
        print(f"  {m.name:6s} weight {m.weight:.2f} → {len(m.chunks):4d} chunks, "
              f"{m.seconds/60:6.1f} min ({share:4.1f}%)")
    transcripts_dir = out_dir / "transcripts"
    print(f"\nShards + manifest written to: {out_dir}")
    print("Commit them, then on EACH machine after `git pull`:\n")
    for m in machines:
        print(f"# ---- on {m.name} ----")
        print(f"git pull")
        print(f"python {WORKER} \\\n"
              f"    --shard {out_dir / ('shard_' + m.name + '.json')} \\\n"
              f"    --audio-root {rel_to} \\\n"
              f"    --out {transcripts_dir}")
        print(f"git add {transcripts_dir} && git commit -m 'transcripts: {m.name} shard' && git push\n")
    print("# ---- then on the audit machine ----")
    print("git pull")
    print(f"python {AUDIT} --source-dir <chunks_text_dir> --out <reports_dir> \\\n"
          f"    --transcripts-dir {transcripts_dir}")
    print("# (or let batch_pipeline.py --resume-from-transcripts drive triage→repair→stitch)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
