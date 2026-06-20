#!/usr/bin/env python3
"""Concurrent Whisper transcription scheduler with a Claude-review pause gate.

The batch pipeline's audit phase transcribes one chapter at a time (single-GPU
assumption in ``batch_pipeline.py`` ``_audit_phase``). This scheduler is the
parallel front-half: it keeps up to N Whisper worker processes running at once
(default 3), each transcribing one chapter, and emits the exact
``<chunk_id>.whisper.json`` files the audit consumes via ``--transcripts-dir``.

Run this first to pre-transcribe a batch 3-wide, then drive
audit→triage→repair→stitch with::

    python batch_pipeline.py ... --transcripts-dir <out>

THE GATE ("allowed to spawn whenever not stopped for claude review")
-------------------------------------------------------------------
Before it spawns each new worker the scheduler checks a *pause gate*. While the
gate is CLOSED ("stopped for claude review") no new worker spawns; the workers
already running are left alone and run to completion. When the gate reopens,
spawning resumes and the pool refills to N. Stopping for review therefore costs
at most the tail of the in-flight chapters, never a hard kill.

Two gate mechanisms (either can stop spawning; combined with OR):

  * Sentinel file  (``--gate-file``, default ``<prep>/_gate/REVIEW.lock``).
    Present ⇒ paused. Toggle it from the review step::

        python parallel_transcribe.py pause  --manifest M --reason "ch07 holistic review"
        python parallel_transcribe.py resume --manifest M

  * Gate command (``--gate-cmd "..."``). Re-run before each spawn; exit 0 ⇒ OK
    to spawn, non-zero ⇒ stopped. Wire this to whatever signals a live review
    (e.g. a lock the holistic reviewer / inspection gate holds).

Resume-safe: a chapter whose chunks are all transcribed is skipped, and
``transcribe_worker.py`` itself skips any chunk whose ``.whisper.json`` exists
(unless ``--overwrite``). Safe to Ctrl-C and re-run.

VRAM note: each worker loads its own large-v3 (~3 GB fp16 weights + activations).
``--concurrency 3`` wants a roomy GPU (H200/A100/4090-class). On a 12 GB card
drop to 1–2 or use ``--backend faster-cpu`` / a smaller ``--model``.

Usage:
    python parallel_transcribe.py run --manifest /path/prep/chunk_manifest.json
    python parallel_transcribe.py run --audio-dir /path/prep/_gen/ch07 --out /path/transcripts
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}

# Cooperative stop flag, set by SIGINT/SIGTERM. We stop *spawning* and let the
# in-flight workers drain (their per-chunk output is atomic and resume-safe).
_STOP = False


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _locate(name: str) -> Path:
    """Find a companion script as a sibling (repo-bundle / cloud layout, where the
    worker sits next to this file) or in the audiobook-audit skill (installed-skills
    layout). Mirrors split_shards.py so the same file works in both places."""
    sibling = _HERE / name
    if sibling.exists():
        return sibling
    return _HERE.parent.parent / "audiobook-audit" / name


WORKER = _locate("transcribe_worker.py")


def _chapter_of(chunk_id: str) -> str:
    """``ch00_5_0003`` -> ``ch00_5`` (chapter may contain '_'; strip the chunk index)."""
    return chunk_id.rsplit("_", 1)[0]


# ---------------------------------------------------------------------------
# Job discovery
# ---------------------------------------------------------------------------

@dataclass
class Job:
    name: str                       # chapter id, or "<chapter>.partN" when split
    chunks: List[Tuple[str, Path]]  # (chunk_id, absolute audio path)
    shard_path: Optional[Path] = None
    rc: Optional[int] = None


def _pending(chunks: List[Tuple[str, Path]], out_dir: Path, overwrite: bool) -> List[Tuple[str, Path]]:
    """Drop chunks already transcribed (resume) and chunks whose audio is missing."""
    keep: List[Tuple[str, Path]] = []
    for cid, ap in chunks:
        if not overwrite and (out_dir / f"{cid}.whisper.json").exists():
            continue
        if not ap.exists():
            _log(f"  WARN {cid}: audio missing at {ap} — skipped")
            continue
        keep.append((cid, ap))
    return keep


def _manifest_helpers():
    """Manifest accessors. Prefer the batch-pipeline's _common (full fidelity);
    fall back to self-contained equivalents so this script also runs from the repo
    bundle / cloud pod, where _common.py isn't shipped. The fallbacks mirror
    _common exactly: chapter == ``source_file_id``, chunks ordered by
    ``sequence_in_source``, audio at ``<prep>/_gen/<chapter>/<chunk_id>.mp3``."""
    try:
        from _common import PrepLayout, all_chapter_ids, chunks_for_chapter, load_manifest

        def audio_path(prep_root: Path, cid: str) -> Path:
            return PrepLayout(prep_root).audio_path(cid)

        return load_manifest, all_chapter_ids, chunks_for_chapter, audio_path
    except Exception:
        def load_manifest(path: Path) -> dict:
            return json.loads(Path(path).read_text(encoding="utf-8"))

        def all_chapter_ids(m: dict) -> list:
            seen, out = set(), []
            for c in m.get("chunks", []):
                sid = c.get("source_file_id")
                if sid and sid not in seen:
                    seen.add(sid)
                    out.append(sid)
            return out

        def chunks_for_chapter(m: dict, chap: str) -> list:
            out = [c for c in m.get("chunks", []) if c.get("source_file_id") == chap]
            out.sort(key=lambda c: int(c.get("sequence_in_source") or 0))
            return out

        def audio_path(prep_root: Path, cid: str) -> Path:
            return Path(prep_root) / "_gen" / cid.rsplit("_", 1)[0] / f"{cid}.mp3"

        return load_manifest, all_chapter_ids, chunks_for_chapter, audio_path


def discover_from_manifest(manifest_path: Path, only: Optional[set],
                           out_dir: Path, overwrite: bool,
                           max_per_job: Optional[int]) -> List[Job]:
    load_manifest, all_chapter_ids, chunks_for_chapter, audio_path = _manifest_helpers()
    prep_root = manifest_path.parent
    manifest = load_manifest(manifest_path)
    chapter_ids = [c for c in all_chapter_ids(manifest) if (only is None or c in only)]
    return _build_jobs(
        [(cid, [(ch["chunk_id"], audio_path(prep_root, ch["chunk_id"]))
                for ch in chunks_for_chapter(manifest, cid)])
         for cid in chapter_ids],
        out_dir, overwrite, max_per_job,
    )


def discover_from_audio_dir(audio_dir: Path, only: Optional[set],
                            out_dir: Path, overwrite: bool,
                            max_per_job: Optional[int]) -> List[Job]:
    by_chapter: dict[str, List[Tuple[str, Path]]] = {}
    for p in sorted(audio_dir.iterdir()):
        if p.suffix.lower() not in AUDIO_EXTS:
            continue
        cid = p.stem
        chap = _chapter_of(cid)
        if only is not None and chap not in only:
            continue
        by_chapter.setdefault(chap, []).append((cid, p.resolve()))
    return _build_jobs(list(by_chapter.items()), out_dir, overwrite, max_per_job)


def _build_jobs(chapters: List[Tuple[str, List[Tuple[str, Path]]]],
                out_dir: Path, overwrite: bool,
                max_per_job: Optional[int]) -> List[Job]:
    jobs: List[Job] = []
    for chap, chunks in chapters:
        chunks = sorted(chunks, key=lambda t: t[0])
        pend = _pending(chunks, out_dir, overwrite)
        if not pend:
            continue
        if max_per_job and len(pend) > max_per_job:
            for i in range(0, len(pend), max_per_job):
                part = pend[i:i + max_per_job]
                jobs.append(Job(name=f"{chap}.part{i // max_per_job + 1}", chunks=part))
        else:
            jobs.append(Job(name=chap, chunks=pend))
    return jobs


# ---------------------------------------------------------------------------
# The review gate
# ---------------------------------------------------------------------------

@dataclass
class Gate:
    gate_file: Optional[Path] = None
    gate_cmd: Optional[str] = None
    _last_reason: str = field(default="", repr=False)

    def is_open(self) -> bool:
        """True ⇒ OK to spawn. False ⇒ stopped for claude review."""
        if self.gate_file and self.gate_file.exists():
            try:
                self._last_reason = self.gate_file.read_text(encoding="utf-8").strip() or "gate file present"
            except OSError:
                self._last_reason = "gate file present"
            return False
        if self.gate_cmd:
            rc = subprocess.run(self.gate_cmd, shell=True, capture_output=True, text=True).returncode
            if rc != 0:
                self._last_reason = f"gate-cmd exited {rc}: {self.gate_cmd}"
                return False
        self._last_reason = ""
        return True

    @property
    def reason(self) -> str:
        return self._last_reason


# ---------------------------------------------------------------------------
# Worker pool
# ---------------------------------------------------------------------------

def _write_shard(job: Job, shards_dir: Path, model: str) -> Path:
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard = {
        "machine": "local",
        "model": model,
        "chunks": [{"chunk_id": cid, "audio_path": str(ap)} for cid, ap in job.chunks],
    }
    path = shards_dir / f"job_{job.name}.json"
    path.write_text(json.dumps(shard, indent=2), encoding="utf-8")
    return path


def _spawn(job: Job, out_dir: Path, logs_dir: Path, *, model: str, backend: str,
           language: str, beam: int, overwrite: bool):
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{job.name}.log"
    cmd = [
        sys.executable, str(WORKER),
        "--shard", str(job.shard_path),
        "--out", str(out_dir),
        "--model", model,
        "--backend", backend,
        "--language", language,
        "--beam-size", str(beam),
    ]
    if overwrite:
        cmd.append("--overwrite")
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    return proc, fh, log_path


def run_pool(jobs: List[Job], out_dir: Path, *, concurrency: int, gate: Gate,
             model: str, backend: str, language: str, beam: int, overwrite: bool,
             poll: float, stagger: float, kill_on_stop: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "_shards"
    logs_dir = out_dir / "_logs"
    for job in jobs:
        job.shard_path = _write_shard(job, shards_dir, model)

    total = len(jobs)
    pending = list(reversed(jobs))           # pop() from the end == FIFO
    running: list = []                        # (proc, fh, job, log_path)
    done = failed = 0
    paused_announced = False
    drain_announced = False

    _log(f"Pool: {total} job(s), concurrency={concurrency}, model={model}, backend={backend}")
    _log(f"Output: {out_dir}")
    if gate.gate_file:
        _log(f"Gate file: {gate.gate_file}  (present ⇒ paused)")
    if gate.gate_cmd:
        _log(f"Gate cmd:  {gate.gate_cmd}  (non-zero ⇒ paused)")

    while pending or running:
        # 1. Reap finished workers.
        still: list = []
        for proc, fh, job, log_path in running:
            if proc.poll() is None:
                still.append((proc, fh, job, log_path))
                continue
            fh.close()
            job.rc = proc.returncode
            if proc.returncode == 0:
                done += 1
                _log(f"  ✓ {job.name} done ({done + failed}/{total})")
            else:
                failed += 1
                _log(f"  ✗ {job.name} FAILED rc={proc.returncode} — see {log_path}")
        running = still

        # 2. Spawn while a slot is free, the gate is open, and we're not stopping.
        while pending and len(running) < concurrency and not _STOP:
            if not gate.is_open():
                if not paused_announced:
                    _log(f"  ⏸  paused for claude review — {gate.reason} "
                         f"({len(running)} in flight, {len(pending)} queued)")
                    paused_announced = True
                break
            if paused_announced:
                _log("  ▶  gate open — resuming spawns")
                paused_announced = False
            job = pending.pop()
            proc, fh, log_path = _spawn(
                job, out_dir, logs_dir, model=model, backend=backend,
                language=language, beam=beam, overwrite=overwrite)
            running.append((proc, fh, job, log_path))
            _log(f"  ▸ spawned {job.name} ({len(job.chunks)} chunk(s)) "
                 f"[{len(running)}/{concurrency} busy, {len(pending)} queued]")
            if stagger > 0 and pending and len(running) < concurrency:
                time.sleep(stagger)  # avoid 3 simultaneous model loads hammering the GPU

        # 3. Stop requested: drain or kill the in-flight workers, then exit.
        if _STOP and running and not drain_announced:
            if kill_on_stop:
                _log(f"  stop: terminating {len(running)} in-flight worker(s)…")
                for proc, fh, job, _lp in running:
                    proc.terminate()
            else:
                _log(f"  stop: waiting for {len(running)} in-flight worker(s) to finish "
                     f"(re-send signal or use --kill-on-stop to abort)…")
            drain_announced = True
        if _STOP and not running:
            break

        time.sleep(poll)

    _log(f"Done. {done} ok, {failed} failed of {total} job(s).")
    if _STOP and pending:
        _log(f"Stopped with {len(pending)} job(s) un-started — re-run to resume.")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Gate file location + pause/resume
# ---------------------------------------------------------------------------

def default_gate_file(args) -> Optional[Path]:
    if getattr(args, "gate_file", None):
        return Path(args.gate_file)
    if getattr(args, "manifest", None):
        return Path(args.manifest).parent / "_gate" / "REVIEW.lock"
    if getattr(args, "out", None):
        return Path(args.out).parent / "_gate" / "REVIEW.lock"
    return None


def cmd_pause(args) -> int:
    gf = default_gate_file(args)
    if gf is None:
        _log("ERROR: pass --gate-file or --manifest so the gate location is known.")
        return 2
    gf.parent.mkdir(parents=True, exist_ok=True)
    gf.write_text(f"PAUSED {now_iso()} — {args.reason}", encoding="utf-8")
    _log(f"Gate CLOSED (stopped for claude review): {gf}\n  reason: {args.reason}")
    return 0


def cmd_resume(args) -> int:
    gf = default_gate_file(args)
    if gf is None:
        _log("ERROR: pass --gate-file or --manifest so the gate location is known.")
        return 2
    if gf.exists():
        gf.unlink()
        _log(f"Gate OPEN (review cleared): {gf}")
    else:
        _log(f"Gate already open (no file at {gf}).")
    return 0


def cmd_run(args) -> int:
    only = set(c.strip() for c in args.chapters.split(",") if c.strip()) if args.chapters else None

    if args.manifest:
        out_dir = Path(args.out) if args.out else Path(args.manifest).parent / "transcription" / "transcripts"
        jobs = discover_from_manifest(Path(args.manifest), only, out_dir, args.overwrite, args.max_chunks_per_job)
    elif args.audio_dir:
        if not args.out:
            _log("ERROR: --audio-dir requires --out (where transcripts go).")
            return 2
        out_dir = Path(args.out)
        jobs = discover_from_audio_dir(Path(args.audio_dir), only, out_dir, args.overwrite, args.max_chunks_per_job)
    else:
        _log("ERROR: pass --manifest or --audio-dir.")
        return 2

    if not jobs:
        _log("Nothing to transcribe — every chapter already has its transcripts. (Use --overwrite to redo.)")
        return 0

    gate = Gate(gate_file=default_gate_file(args), gate_cmd=args.gate_cmd)

    if args.dry_run:
        _log(f"DRY RUN — {len(jobs)} job(s), concurrency={args.concurrency}:")
        for j in jobs:
            _log(f"  {j.name}: {len(j.chunks)} chunk(s)")
        gf = gate.gate_file
        _log(f"Would write transcripts to: {out_dir}")
        _log(f"Gate file: {gf}  (currently {'CLOSED' if gf and gf.exists() else 'open'})")
        return 0

    return run_pool(
        jobs, out_dir,
        concurrency=args.concurrency, gate=gate,
        model=args.model, backend=args.backend, language=args.language,
        beam=args.beam_size, overwrite=args.overwrite,
        poll=args.poll_interval, stagger=args.spawn_stagger,
        kill_on_stop=args.kill_on_stop,
    )


def _install_signal_handlers() -> None:
    def _handle(signum, _frame):
        global _STOP
        if _STOP:  # second Ctrl-C: hard exit
            _log("Second signal — exiting now.")
            raise SystemExit(130)
        _STOP = True
        _log(f"Signal {signum} received — will stop spawning new workers.")
    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Concurrent Whisper transcription with a Claude-review pause gate.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Transcribe a batch N-wide (default 3).")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="chunk_manifest.json — discover chapters/chunks via PrepLayout.")
    src.add_argument("--audio-dir", help="A directory of chunk audio files (grouped by chapter prefix).")
    r.add_argument("--out", help="Transcripts output dir (default <prep>/transcription/transcripts).")
    r.add_argument("--chapters", help="Comma list to restrict to (e.g. ch07,ch08). Default: all.")
    r.add_argument("--concurrency", type=int, default=3, help="Max concurrent Whisper workers (default 3).")
    r.add_argument("--model", default="large-v3", help="Whisper model (default large-v3).")
    r.add_argument("--backend", default="auto",
                   choices=["auto", "mlx", "faster-cuda", "faster-cpu"],
                   help="Transcription backend (default auto: CUDA > MLX > CPU).")
    r.add_argument("--language", default="en")
    r.add_argument("--beam-size", type=int, default=5)
    r.add_argument("--max-chunks-per-job", type=int, default=None,
                   help="Split a chapter into jobs of at most N chunks so few/large "
                        "chapters still fill the pool (default: one job per chapter).")
    r.add_argument("--overwrite", action="store_true", help="Re-transcribe even if output exists.")
    r.add_argument("--gate-file", help="Pause sentinel (present ⇒ stop spawning). "
                                       "Default <prep>/_gate/REVIEW.lock.")
    r.add_argument("--gate-cmd", help="Shell command re-checked before each spawn; non-zero ⇒ paused.")
    r.add_argument("--poll-interval", type=float, default=2.0, help="Seconds between pool ticks.")
    r.add_argument("--spawn-stagger", type=float, default=5.0,
                   help="Seconds between consecutive spawns (eases GPU model-load spikes).")
    r.add_argument("--kill-on-stop", action="store_true",
                   help="On SIGINT/SIGTERM terminate in-flight workers instead of draining them.")
    r.add_argument("--dry-run", action="store_true", help="Print the job plan and exit.")
    r.set_defaults(func=cmd_run)

    pa = sub.add_parser("pause", help="Close the gate (stop for claude review).")
    pa.add_argument("--manifest", help="Used to derive the default gate-file location.")
    pa.add_argument("--out", help="Used to derive the default gate-file location.")
    pa.add_argument("--gate-file", help="Explicit gate-file path.")
    pa.add_argument("--reason", default="claude review", help="Recorded in the gate file.")
    pa.set_defaults(func=cmd_pause)

    re = sub.add_parser("resume", help="Open the gate (review cleared).")
    re.add_argument("--manifest", help="Used to derive the default gate-file location.")
    re.add_argument("--out", help="Used to derive the default gate-file location.")
    re.add_argument("--gate-file", help="Explicit gate-file path.")
    re.set_defaults(func=cmd_resume)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    _install_signal_handlers()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
