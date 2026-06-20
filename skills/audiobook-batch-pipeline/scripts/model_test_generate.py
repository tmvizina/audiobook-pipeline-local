#!/usr/bin/env python3
"""model_test_generate.py — standalone A/B generation for auditioning TTS models.

Generates chunk audio for selected chapters with a chosen Speechify model + voice
into a SEPARATE output folder, so you can listen to e.g. ``simba-3.0`` against the
current ``simba-english`` book. It is deliberately isolated:

  * READS chunk text verbatim from ``chunk_manifest.json`` (the same text the book
    was generated from — pronunciation substitutions already applied), so the only
    variable under test is the model/voice.
  * WRITES only under ``--out-dir`` (default ``<prep-root>/model-test/<model>/``).
  * NEVER touches the production manifest, the existing ``audio/chunks/`` audio, or
    the batch pipeline. It mutates only in-memory copies of chunk records.

Reuses the production Speechify client (``speechify_lite.SpeechifyClient`` /
``generate_chunk``) so the call path matches the real pipeline exactly.

Outputs under <out-dir>/<chapter>/:
  <chunk_id>.mp3                     per-chunk audio
  <chunk_id>.speechmarks.json       per-word timings (when the API returns them)
  <chapter>_stitched.mp3            single listenable file (with --stitch, needs ffmpeg)
and <out-dir>/model_test_manifest.json — a run record (model, voice, per-chunk
status, billable chars, elapsed) so the test is self-documenting.

Generation is SERIAL by design (one chunk at a time) — concurrent per-chapter
Speechify generation has caused problems before.

Example:
  python model_test_generate.py --prep-root audiobook-prep/book-1 \
      --chapters ch07 --model simba-3.0 --limit 3 --stitch
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from speechify_lite import (  # noqa: E402
    SpeechifyClient, generate_chunk, resolve_token,
    DEFAULT_VOICE, DEFAULT_LANGUAGE, DEFAULT_URL,
)


def _info(msg: str) -> None:
    print(msg, flush=True)


def _load_manifest_chunks(manifest_path: Path, chapters: list[str], limit: int | None,
                          chunk_ids: set[str] | None = None) -> list[dict]:
    """Return chunk records (copies) for the requested chapters, in order.

    Read-only against the manifest; returns deep copies so generate_chunk's
    in-place edits never reach the real file. If ``chunk_ids`` is given, select
    exactly those chunks (ignoring --chapters/--limit).
    """
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_chunks = data.get("chunks", [])
    wanted = set(chapters)
    out: list[dict] = []
    for c in all_chunks:
        if chunk_ids is not None:
            if c.get("chunk_id") in chunk_ids:
                out.append(copy.deepcopy(c))
            continue
        if c.get("source_file_id") in wanted:
            out.append(copy.deepcopy(c))
    out.sort(key=lambda c: (c.get("source_file_id", ""), c.get("sequence_in_source", 0)))
    if limit is not None:
        # Apply the limit per chapter so a multi-chapter test stays balanced.
        per: dict[str, int] = {}
        kept = []
        for c in out:
            ch = c.get("source_file_id", "")
            if per.get(ch, 0) < limit:
                kept.append(c)
                per[ch] = per.get(ch, 0) + 1
        out = kept
    return out


def _load_title_map(manifest_path: Path) -> dict[str, str]:
    """source_file_id -> authored chapter title (display_name), for renaming."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for s in data.get("source_files", []):
        sid = s.get("source_file_id")
        if sid:
            out[sid] = (s.get("display_name") or sid).strip()
    return out


def _safe_filename(name: str) -> str:
    """Strip filesystem-illegal characters from a chapter title."""
    return "".join("_" if c in '<>:"/\\|?*' else c for c in name).strip().rstrip(".")


def _stitch(chapter: str, chapter_dir: Path, chunk_ids: list[str]) -> Path | None:
    """ffmpeg concat the chapter's mp3s into one file. Best-effort."""
    if not (shutil.which("ffmpeg")):
        _info(f"  [stitch] ffmpeg not on PATH — skipping stitch for {chapter}")
        return None
    mp3s = [chapter_dir / f"{cid}.mp3" for cid in chunk_ids]
    mp3s = [m for m in mp3s if m.exists()]
    if not mp3s:
        return None
    listing = chapter_dir / "_concat.txt"
    listing.write_text("".join(f"file '{m.as_posix()}'\n" for m in mp3s), encoding="utf-8")
    out_mp3 = chapter_dir / f"{chapter}_stitched.mp3"
    # Speechify's /v1/audio/speech returns WAV bytes (written as .mp3 to match the
    # production pipeline's naming), so concat with `-c copy` fails ("exactly one
    # MP3 stream required"). Re-encode to real MP3 instead — robust to WAV inputs.
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
           "-c:a", "libmp3lame", "-q:a", "2", str(out_mp3)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    listing.unlink(missing_ok=True)
    if res.returncode != 0:
        _info(f"  [stitch] ffmpeg failed for {chapter}: {res.stderr[-200:]}")
        return None
    return out_mp3


# ---------------------------------------------------------------------------
# Master chain — configurable ffmpeg post-processing of each generated clip
# ---------------------------------------------------------------------------

def _measure_peak(path: Path) -> float | None:
    """Sample peak (dBFS) of a file via ffmpeg volumedetect; None on failure."""
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (res.stderr or "").splitlines():
        if "max_volume" in line:
            try:
                return float(line.split("max_volume:")[1].split("dB")[0].strip())
            except (ValueError, IndexError):
                return None
    return None


def _master_filter_chain(args, raw: Path) -> str:
    """Build the ffmpeg -af chain from the master-chain flags (order: clean →
    level → limit). Returns 'anull' if nothing is enabled."""
    chain: list[str] = []
    if args.highpass and args.highpass > 0:
        chain.append(f"highpass=f={int(args.highpass)}")     # cut low rumble
    if args.deesser:
        chain.append("deesser")                              # tame sibilance
    if args.norm_mode == "loudnorm":
        chain.append(f"loudnorm=I={args.loudnorm_i}:TP={args.loudnorm_tp}:LRA={args.loudnorm_lra}")
    elif args.norm_mode == "peak":
        peak = _measure_peak(raw)
        gain = (args.peak_tp - peak) if peak is not None else 0.0
        chain.append(f"volume={gain:.2f}dB")                 # peak-normalize to target dBTP
    if args.limiter:
        lin = 10 ** (args.limiter_tp / 20.0)                 # dBTP → linear ceiling for alimiter
        chain.append(f"alimiter=limit={lin:.4f}")
    return ",".join(chain) if chain else "anull"


def _master_chunk(raw: Path, out: Path, args) -> bool:
    """Apply the master chain to one clip, writing a real MP3. False on failure."""
    if not shutil.which("ffmpeg"):
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    af = _master_filter_chain(args, raw)
    cmd = ["ffmpeg", "-y", "-i", str(raw), "-af", af,
           "-c:a", "libmp3lame", "-q:a", "2", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        _info(f"    [master] ffmpeg failed for {raw.name}: {res.stderr[-160:]}")
        return False
    return True


async def _run(args) -> int:
    prep_root = args.prep_root.resolve()
    manifest_path = prep_root / "chunk_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"manifest not found: {manifest_path}")

    out_dir = (args.out_dir or (prep_root / "model-test" / args.model)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    chapters = [c.strip() for c in args.chapters.split(",") if c.strip()]
    cids = set(c.strip() for c in args.chunk_ids.split(",") if c.strip()) if args.chunk_ids else None
    overwrite_ids = set(c.strip() for c in args.overwrite_ids.split(",") if c.strip()) if args.overwrite_ids else set()
    chunks = _load_manifest_chunks(manifest_path, chapters, args.limit, chunk_ids=cids)
    if not chunks:
        raise SystemExit(f"No chunks found for chapters {chapters} in {manifest_path}")

    token = resolve_token(args.token, args.speechify_config or (prep_root / "speechify_config.json"))
    client = SpeechifyClient(
        token,
        url=args.url,
        voice_id=args.voice,
        model=args.model,
        language=(None if args.language.lower() == "none" else args.language),
        request_delay=args.request_delay,
        timeout=args.timeout,
        audio_format=(None if args.audio_format == "default" else args.audio_format),
        loudness_normalization=(True if args.speechify_loudnorm else None),
        text_normalization=(True if args.text_normalization else None),
    )

    _info(f"Model test: model={args.model} voice={args.voice}")
    _info(f"  chapters={chapters}  chunks={len(chunks)}  out_dir={out_dir}")
    _info(f"  (reads manifest text read-only; writes only under out_dir)")

    started = time.monotonic()
    workers = max(1, args.workers)
    _info(f"  parallelism: up to {workers} CHAPTERS at once; chunks SERIAL within a chapter; "
          f"request_delay={args.request_delay}s")

    # The CHAPTER is the unit of parallelism. Chunks of one chapter are never
    # generated concurrently with each other (one chunk per file at a time);
    # up to `workers` different chapters run in parallel.
    chap_chunks: dict[str, list[dict]] = {}
    for c in chunks:
        chap_chunks.setdefault(c.get("source_file_id", "?"), []).append(c)
    for ch in chap_chunks:
        chap_chunks[ch].sort(key=lambda c: c.get("sequence_in_source", 0))

    title_map = _load_title_map(manifest_path)
    book_out = args.book_out.resolve() if args.book_out else None
    if book_out:
        book_out.mkdir(parents=True, exist_ok=True)

    chapter_sem = asyncio.Semaphore(workers)
    progress = {"n": 0}
    records: list[dict] = []
    stitched: dict = {}
    booked: dict = {}

    def _stitch_and_book(ch: str, cids_sorted: list[str]) -> None:
        """Stitch one finished chapter and copy it renamed into --book-out. Sync;
        run via to_thread so ffmpeg doesn't stall other chapters still generating."""
        if not (args.stitch and not args.dry_run):
            return
        src_dir = (out_dir / ch / "mastered") if args.master else (out_dir / ch)
        s = _stitch(ch, src_dir, cids_sorted)
        if not s:
            return
        stitched[ch] = str(s)
        _info(f"  [stitch] {ch} -> {s.name}")
        if book_out:
            dest = book_out / f"{_safe_filename(title_map.get(ch, ch))}.mp3"
            shutil.copy2(s, dest)
            booked[ch] = str(dest)
            _info(f"  [book] {ch} -> {dest.name}")

    async def _process_chapter(ch: str, ch_chunks: list[dict]) -> list[dict]:
        async with chapter_sem:                       # holds one of `workers` chapter slots
            chap_dir = out_dir / ch
            chap_dir.mkdir(parents=True, exist_ok=True)
            recs: list[dict] = []
            for chunk in ch_chunks:                   # SERIAL within this chapter
                cid = chunk.get("chunk_id", "?")
                status = "failed"
                # Hard wall-clock deadline per attempt. generate_chunk can hang
                # indefinitely if a Speechify connection wedges and httpx's own
                # timeout doesn't fire (observed: 4.5h freeze). wait_for cancels
                # the stuck request (CancelledError is a BaseException, so
                # generate_chunk's `except Exception` won't swallow it) and we retry.
                for attempt in range(args.chunk_retries + 1):
                    try:
                        status = await asyncio.wait_for(
                            generate_chunk(chunk, client=client, audio_out_dir=chap_dir,
                                           overwrite=(args.overwrite or cid in overwrite_ids),
                                           dry_run=args.dry_run),
                            timeout=args.chunk_timeout,
                        )
                        break
                    except asyncio.TimeoutError:
                        _info(f"  [timeout] {ch}/{cid} attempt {attempt + 1}/{args.chunk_retries + 1} "
                              f"(>{args.chunk_timeout}s) — cancelled, retrying")
                        await asyncio.sleep(2)        # let a wedged connection settle
                sp = chunk.get("speechify", {})
                mastered = False
                if args.master and not args.dry_run and status in {"generated", "skipped_existing"}:
                    mastered = _master_chunk(chap_dir / f"{cid}.mp3",
                                             chap_dir / "mastered" / f"{cid}.mp3", args)
                progress["n"] += 1
                _info(f"  [{progress['n']}/{len(chunks)}] {ch}/{cid}: {status}"
                      + (f" ({sp.get('billable_characters')} chars)" if status == "generated" else ""))
                recs.append({
                    "chunk_id": cid, "chapter": ch, "status": status,
                    "billable_characters": sp.get("billable_characters"),
                    "audio_file": sp.get("audio_file"),
                    "error": (sp.get("generation_attempts") or [{}])[-1].get("error") if status == "failed" else None,
                    "mastered": mastered,
                })
            # Chapter done → stitch + rename it now (each chapter as it finishes).
            await asyncio.to_thread(_stitch_and_book, ch, [r["chunk_id"] for r in recs])
            return recs

    try:
        chap_results = await asyncio.gather(
            *(_process_chapter(ch, chap_chunks[ch]) for ch in sorted(chap_chunks)))
        for recs in chap_results:
            records.extend(recs)
    finally:
        await client.close()

    elapsed = round(time.monotonic() - started, 1)
    gen = sum(1 for r in records if r["status"] == "generated")
    failed = sum(1 for r in records if r["status"] == "failed")
    total_chars = sum((r["billable_characters"] or 0) for r in records)
    run_record = {
        "model": args.model, "voice": args.voice, "url": args.url,
        "language": args.language, "prep_root": str(prep_root),
        "generation": {
            "audio_format": args.audio_format,
            "speechify_loudness_normalization": bool(args.speechify_loudnorm),
            "text_normalization": bool(args.text_normalization),
        },
        "master_chain": ({
            "norm_mode": args.norm_mode,
            "loudnorm": f"I={args.loudnorm_i}:TP={args.loudnorm_tp}:LRA={args.loudnorm_lra}",
            "peak_tp": args.peak_tp, "highpass": args.highpass,
            "deesser": bool(args.deesser),
            "limiter": (args.limiter_tp if args.limiter else None),
        } if args.master else None),
        "chapters": chapters, "limit": args.limit,
        "chunks_total": len(records), "generated": gen, "failed": failed,
        "total_billable_characters": total_chars,
        "approx_cost_usd_at_10_per_million": round(total_chars / 1_000_000 * 10, 4),
        "elapsed_seconds": elapsed,
        "workers": workers,
        "stitched": stitched,
        "booked": booked,
        "book_out": str(book_out) if book_out else None,
        "chunks": records,
    }
    (out_dir / "model_test_manifest.json").write_text(
        json.dumps(run_record, indent=2), encoding="utf-8")

    _info("")
    _info(f"Done in {elapsed}s — generated={gen} failed={failed} "
          f"chars={total_chars} (~${run_record['approx_cost_usd_at_10_per_million']} at $10/1M)")
    _info(f"  run record: {out_dir / 'model_test_manifest.json'}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Standalone A/B TTS-model generation into a separate folder.")
    p.add_argument("--prep-root", type=Path, default=Path("audiobook-prep/book-1"))
    p.add_argument("--chapters", default="ch07", help="Comma-separated chapter ids, e.g. ch07,ch08")
    p.add_argument("--model", default="simba-3.0", help="Speechify model id (e.g. simba-3.0, simba-english).")
    p.add_argument("--voice", default=DEFAULT_VOICE, help="Speechify voice id.")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output dir (default: <prep-root>/model-test/<model>).")
    p.add_argument("--limit", type=int, default=None,
                   help="Max chunks PER chapter (for a cheap probe). Omit for the whole chapter.")
    p.add_argument("--chunk-ids", default=None,
                   help="Comma-separated exact chunk ids to generate (e.g. ch00_0037,ch00_0038); "
                        "overrides --chapters/--limit.")
    p.add_argument("--overwrite-ids", default=None,
                   help="Comma-separated chunk ids to force-regenerate; all OTHER chunks of the "
                        "selected chapters are reused from cache. Lets you regenerate a few chunks "
                        "but still stitch the FULL chapter.")
    p.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language tag, or 'none' to omit.")
    p.add_argument("--url", default=DEFAULT_URL, help="Speechify endpoint override.")
    p.add_argument("--request-delay", type=float, default=15.0,
                   help="Seconds between requests (rate-limit safety; production default 15).")
    p.add_argument("--workers", type=int, default=1,
                   help="Concurrent Speechify generations in flight (default 1 = serial).")
    p.add_argument("--timeout", type=float, default=90.0,
                   help="Per-request httpx timeout (s). Lower than the 180 default so a hung "
                        "read fails fast and retries.")
    p.add_argument("--chunk-timeout", type=float, default=180.0,
                   help="Hard wall-clock deadline per chunk attempt (s); a stuck request is "
                        "cancelled and retried so the run can never freeze.")
    p.add_argument("--chunk-retries", type=int, default=3,
                   help="Retries after a chunk hits --chunk-timeout before giving up on it.")
    p.add_argument("--book-out", type=Path, default=None,
                   help="If set, copy each stitched chapter here renamed to its authored title "
                        "(e.g. 'Chapter 01 - The First Broken Seal.mp3'). Implies per-chapter stitch.")
    p.add_argument("--token", default=None, help="Speechify token (else env/config).")
    p.add_argument("--speechify-config", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true", help="Regenerate even if the mp3 exists.")
    p.add_argument("--stitch", action="store_true", help="Also concat each chapter's mp3s (needs ffmpeg).")
    p.add_argument("--dry-run", action="store_true", help="List what would generate; no API calls.")

    # --- Generation options (Speechify request) ---
    gen = p.add_argument_group("Speechify generation options")
    gen.add_argument("--audio-format", default="mp3", choices=["default", "mp3", "ogg", "aac", "wav"],
                     help="Request format from Speechify (default mp3 — avoids the WAV-in-.mp3 re-encode; "
                          "'default' omits the field, letting Speechify return WAV).")
    gen.add_argument("--speechify-loudnorm", action="store_true",
                     help="Enable Speechify's OWN loudness normalization (~-14 LUFS / -2 dBTP). "
                          "Off by default — too hot for audiobook; master downstream instead.")
    gen.add_argument("--text-normalization", action="store_true",
                     help="Enable Speechify text normalization (numbers/dates -> words).")

    # --- Master chain (ffmpeg post-processing of each clip) ---
    mas = p.add_argument_group("Master chain (ffmpeg post-processing)")
    mas.add_argument("--master", action="store_true",
                     help="Apply the master chain to each clip -> <chapter>/mastered/<chunk>.mp3.")
    mas.add_argument("--norm-mode", default="loudnorm", choices=["loudnorm", "peak", "none"],
                     help="Leveling: loudnorm (I/TP/LRA, default), peak (gain to a target dBTP), or none.")
    mas.add_argument("--loudnorm-i", type=float, default=-19.0, help="loudnorm integrated loudness (LUFS).")
    mas.add_argument("--loudnorm-tp", type=float, default=-3.0, help="loudnorm true-peak ceiling (dBTP).")
    mas.add_argument("--loudnorm-lra", type=float, default=7.0, help="loudnorm loudness range target (LU).")
    mas.add_argument("--peak-tp", type=float, default=-3.0, help="Target true peak (dBTP) for --norm-mode peak.")
    mas.add_argument("--highpass", type=float, default=0.0, help="High-pass cutoff Hz (0 = off; ~80 cuts rumble).")
    mas.add_argument("--deesser", action="store_true", help="De-ess to tame sibilance.")
    mas.add_argument("--limiter", action="store_true", help="Add a true-peak limiter after leveling.")
    mas.add_argument("--limiter-tp", type=float, default=-1.5, help="Limiter ceiling (dBTP) when --limiter.")

    args = p.parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
