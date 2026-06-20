#!/usr/bin/env python3
"""batch_pipeline.py — end-to-end per-chapter audiobook orchestrator.

Drives generation → audit → auto-triage → repair → re-audit → repair → stitch
for a batch of chapters. Designed to replace the manual stage4 → stage4_v2 →
assemble flow with one command per batch.

Run with --help for flags. See SKILL.md for the workflow contract.
"""
from __future__ import annotations

import argparse
import asyncio
import faulthandler
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

# A native (C-level) crash in a dependency — e.g. ctranslate2/CUDA — kills the
# process with no Python traceback. faulthandler dumps the stack of every thread
# to stderr (captured in the run log) when that happens, so silent deaths become
# diagnosable. Also mirror it to a crash log next to the scripts.
faulthandler.enable()
try:
    faulthandler.enable(file=open(Path(__file__).resolve().parent / "_crash.log", "a", encoding="utf-8"))
except Exception:
    pass

# Windows consoles default to cp1252, which can't encode the → / … in our progress
# logs and crashes mid-run. Force UTF-8 on stdout/stderr before anything prints.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# This script and its siblings live in the same directory.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    BatchResult, ChapterResult, IssueCounts, PassResult, PrepLayout,
    TriageDecision, atomic_write_json, atomic_write_json_async,
    chunks_for_chapter, load_manifest,
    make_batch_id, now_iso, pick_chapters,
)
from auto_triage import build_qa_report_md, triage_chunk_issues  # noqa: E402
from holistic_review import review_chapter, ReviewConfig  # noqa: E402
from chapter_report import (  # noqa: E402
    derive_status, render_batch_summary, render_chapter_report,
)
from speechify_lite import (  # noqa: E402
    SpeechifyClient, generate_chunk, load_config, resolve_token,
)

# ---------------------------------------------------------------------------
# Sibling-skill paths
# ---------------------------------------------------------------------------

SKILLS_DIR = SCRIPT_DIR.parent.parent
AUDIT_SCRIPT = SKILLS_DIR / "audiobook-audit" / "audit_audiobook.py"
REPAIR_SCRIPT = SKILLS_DIR / "audiobook-audio-repair-executor" / "scripts" / "repair_executor.py"

# Default prep root: the current production prep dir (simba-3.0). Override with
# --prep-root for the older book-1/ prep, the prequel, or Book 2.
DEFAULT_PREP_ROOT = SKILLS_DIR.parent / "audiobook-prep" / "book-1-simba-3.0"


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def info(msg: str) -> None: print(msg, flush=True)
def warn(msg: str) -> None: print(f"WARN: {msg}", file=sys.stderr, flush=True)
def err(msg: str)  -> None: print(f"ERROR: {msg}", file=sys.stderr, flush=True)
def ok(msg: str)   -> None: print(msg, flush=True)


# ---------------------------------------------------------------------------
# Staging: copy each chunk's "best-version" audio + source into the audit dir
# ---------------------------------------------------------------------------

def _best_audio_for_chunk(
    chunk_id: str,
    *,
    layout: PrepLayout,
    batch_id: str,
    pass_idx: int,
) -> Path:
    """Pick the freshest patched audio for chunk; fall back to original chunk MP3.

    For pass N, prefer patched output from passes 1..N-1 (highest first), then
    fall back to the original generation.
    """
    for p in range(pass_idx, 0, -1):
        patched_dir = layout.repairs_pass_dir(batch_id, _chapter_of(chunk_id), p) / chunk_id / "patched"
        if patched_dir.exists():
            wavs = sorted(patched_dir.glob("*_repaired_v*.wav"),
                          key=lambda f: f.stat().st_mtime, reverse=True)
            if wavs:
                return wavs[0]
    return layout.audio_path(chunk_id)


def _chapter_of(chunk_id: str) -> str:
    """Chunk IDs are <chapter>_<NNNN>, e.g. ch07_0023."""
    return chunk_id.rsplit("_", 1)[0]


def _chunk_ship_state(
    chunk_id: str,
    *,
    layout: PrepLayout,
    batch_id: str,
    pass_idx: int,
) -> tuple[str, dict]:
    """S2 (Change C): decide whether a chunk's repair is verified enough to SHIP.

    Reads the freshest ``repairs_passN/<chunk>/reports/*repair_report.json`` and
    returns ``(ship_state, grades)`` where ship_state is:
      * ``"verified"`` — every graded issue is A or B, with no errors and nothing
        left for human review → safe to assemble into the *final* mp3;
      * ``"reverted"`` — a patch exists but did not clear the bar (any C/D/F /
        Manual Review / error) → fall back to the audited pass0 original;
      * ``"none"`` — no repair report found.

    This is the binding that stops unverified patches (the baseline's 41
    ``needs_review`` spans) from reaching listeners: ``stitch_chapter`` only
    ships a patched render when this returns ``"verified"``.
    """
    for p in range(pass_idx, 0, -1):
        reports_dir = (layout.repairs_pass_dir(batch_id, _chapter_of(chunk_id), p)
                       / chunk_id / "reports")
        if not reports_dir.exists():
            continue
        hits = sorted(reports_dir.glob("*repair_report.json"),
                      key=lambda f: f.stat().st_mtime, reverse=True)
        if not hits:
            continue
        try:
            report = json.loads(hits[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        counts = report.get("counts", {}) or {}
        grades = counts.get("grades", {}) or {}
        errors = counts.get("errors", 0) or 0
        needs_review = counts.get("needs_review", 0) or 0
        verified = bool(grades) and set(grades) <= {"A", "B"} and not errors and not needs_review
        # S5: pass0-anchored severity-delta veto. Even an A/B patch is held if the
        # post-patch re-audit shows the chunk's total issue severity ROSE vs its
        # pass0 baseline — i.e. the splice cleared its own span but degraded the
        # chunk elsewhere (a regression the span-window grade cannot see). Best
        # effort: only vetoes when both audits are readable; otherwise grade stands.
        if verified:
            pre = _chunk_audit_severity(chunk_id, layout=layout, batch_id=batch_id, pass_idx=0)
            post = _chunk_audit_severity(chunk_id, layout=layout, batch_id=batch_id, pass_idx=p)
            if pre is not None and post is not None and post > pre:
                return "reverted", grades
        return ("verified" if verified else "reverted"), grades
    return "none", {}


def _repair_lane(grades: dict, ship_state: str) -> str:
    """S2 (Changes A+B): map a chunk's repair grade + ship-state to one of four
    routing lanes. The lane records the disposition the executor's pass loop acts
    on: `retry` chunks (improved-but-not-cleared, C) get another repair pass;
    `revert` chunks (D/F or severity-vetoed) keep pass0; verified A/B ships.
    """
    if not grades:
        return ""                       # no patch generated for this chunk
    if ship_state == "verified":
        return "approve" if "A" in grades else "approve-listen"   # A / B
    if "C" in grades:
        return "retry"                  # engaged, below gate — worth regenerating
    return "revert"                     # D / F / severity-vetoed — fall back to pass0


def _chunk_audit_severity(
    chunk_id: str,
    *,
    layout: PrepLayout,
    batch_id: str,
    pass_idx: int,
) -> Optional[int]:
    """Total weighted issue severity for a chunk from audit_pass{pass_idx}
    (critical=3, major=2, minor=1), or None if that audit / chunk is missing.
    Used by S5's regression veto to compare post-patch vs pass0 baseline."""
    rpt = (layout.audit_pass_dir(batch_id, _chapter_of(chunk_id), pass_idx)
           / "audiobook_audit_report.json")
    if not rpt.exists():
        return None
    try:
        data = json.loads(rpt.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    weight = {"critical": 3, "major": 2, "minor": 1}
    for c in data.get("chunks", []):
        if c.get("chunk_id") == chunk_id:
            return sum(weight.get(i.get("severity"), 1) for i in c.get("issues", []))
    return None


def stage_pass_audio(
    chapter_id: str,
    chunk_ids: list[str],
    *,
    layout: PrepLayout,
    batch_id: str,
    pass_idx: int,
) -> tuple[Path, Path]:
    """Copy/transcode best-available audio + source for each chunk into a staging dir.

    Returns (source_dir, audio_dir) that downstream tooling (audit + repair) can
    point at. Audio is always normalized to <chunk_id>.mp3 so basename pairing
    works regardless of WAV/MP3 mix.
    """
    chapter_root = layout.chapter_dir(batch_id, chapter_id)
    source_dir = chapter_root / "staging" / "source"
    audio_dir = chapter_root / "staging" / f"pass{pass_idx}" / "audio"
    source_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    for cid in chunk_ids:
        # Source: symlink (cheap, no copy) original chunk text into staging/source
        src_txt = layout.chunks_source_dir / f"{cid}.txt"
        dst_txt = source_dir / f"{cid}.txt"
        if src_txt.exists() and not dst_txt.exists():
            try:
                dst_txt.symlink_to(src_txt.resolve())
            except OSError:
                shutil.copy2(src_txt, dst_txt)

        # Audio: pick best version, normalize to <cid>.mp3 in this pass's audio dir
        best = _best_audio_for_chunk(cid, layout=layout, batch_id=batch_id, pass_idx=pass_idx)
        dst_audio = audio_dir / f"{cid}.mp3"
        if dst_audio.exists():
            continue
        if not best.exists():
            warn(f"[stage] best audio not found for {cid}: {best}")
            continue
        if best.suffix.lower() == ".wav":
            _transcode_wav_to_mp3(best, dst_audio)
        else:
            try:
                dst_audio.symlink_to(best.resolve())
            except OSError:
                shutil.copy2(best, dst_audio)

    return source_dir, audio_dir


def _transcode_wav_to_mp3(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-c:a", "libmp3lame", "-b:a", "128k",
        "-ar", "44100", "-ac", "1", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg wav→mp3 failed: {res.stderr[-300:]}")


# ---------------------------------------------------------------------------
# Audit dispatch
# ---------------------------------------------------------------------------

def run_audit(
    source_dir: Path,
    audio_dir: Path,
    out_dir: Path,
    *,
    whisper_model: str,
    second_pass: bool,
    dry_run: bool,
    transcripts_dir: Optional[Path] = None,
) -> Optional[dict]:
    """Run audit_audiobook.py and return the parsed report JSON.

    When `transcripts_dir` is given, the audit consumes precomputed large-v3
    transcripts from it (the two-machine flow) instead of transcribing inline —
    used for the first audit pass only; re-audits after repair must transcribe
    the freshly-patched audio.
    """
    if dry_run:
        info(f"  [audit] dry-run: would audit {audio_dir} → {out_dir}"
             f"{' (from transcripts)' if transcripts_dir else ''}"
             f"{' (2-pass consensus)' if second_pass else ''}")
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(AUDIT_SCRIPT),
        "--source-dir", str(source_dir),
        "--audio-dir", str(audio_dir),
        "--out", str(out_dir),
        "--model", whisper_model,
    ]
    if transcripts_dir is not None:
        cmd += ["--transcripts-dir", str(transcripts_dir)]
    if second_pass:
        cmd.append("--second-whisper-pass")
    info(f"  [audit] {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        err(f"  [audit] failed rc={res.returncode}: {res.stderr[-400:]}")
        return None
    report_path = out_dir / "audiobook_audit_report.json"
    if not report_path.exists():
        err(f"  [audit] no report produced at {report_path}")
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def issue_counts_from_audit(report: dict) -> IssueCounts:
    """Sum severity counts across all chunks in an audit report."""
    if not report:
        return IssueCounts()
    counts = IssueCounts()
    for chunk in report.get("chunks", []):
        for iss in chunk.get("issues", []):
            sev = (iss.get("severity") or "minor").lower()
            counts.total += 1
            if sev == "critical":
                counts.critical += 1
            elif sev == "major":
                counts.major += 1
            else:
                counts.minor += 1
    return counts


# ---------------------------------------------------------------------------
# Repair dispatch (per chunk)
# ---------------------------------------------------------------------------

def run_repair_for_chunk(
    *,
    chunk_id: str,
    qa_report_path: Path,
    source_text_path: Path,
    audio_path: Path,
    out_dir: Path,
    manifest_path: Path,
    speechify_config: Path,
    whisper_model: str,
    execute: bool,
    voice: str = "",
    model: str = "",
    judge_model: str = "sonnet",
    use_llm_judge: bool = True,
) -> tuple[int, str, dict]:
    """Invoke repair_executor.py for one chunk; return (rc, log_tail, repair_report_dict)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(REPAIR_SCRIPT),
        "--manifest", str(manifest_path),
        "--qa-report", str(qa_report_path),
        "--source-text", str(source_text_path),
        "--audio", str(audio_path),
        "--out", str(out_dir),
        "--whisper-model", whisper_model,
        "--speechify-config", str(speechify_config),
        "--judge-model", judge_model,
    ]
    # Keep patched passages in the exact voice/model this chapter was generated with.
    if voice:
        cmd += ["--voice", voice]
    if model:
        cmd += ["--model", model]
    if not use_llm_judge:
        cmd.append("--no-llm-judge")
    if execute:
        cmd.append("--execute")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-15:])

    # Try to find the report JSON the executor wrote.
    repair_report = {}
    for cand in (out_dir / "reports").glob("*_repair_report.json"):
        try:
            repair_report = json.loads(cand.read_text(encoding="utf-8"))
            break
        except (json.JSONDecodeError, OSError):
            continue
    return res.returncode, log_tail, repair_report


def collect_grades_from_repair(repair_report: dict) -> dict[str, int]:
    """Extract per-issue grades from a repair_report.json."""
    grades: dict[str, int] = defaultdict(int)
    for iss in repair_report.get("issues", []):
        g = iss.get("grade") or iss.get("status") or "unknown"
        grades[g] += 1
    return dict(grades)


# ---------------------------------------------------------------------------
# Generation step
# ---------------------------------------------------------------------------

async def generate_chapter(
    chapter_chunks: list[dict],
    *,
    manifest: dict,
    manifest_path: Path,
    layout: PrepLayout,
    client: SpeechifyClient,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, int]:
    """Generate every chunk for one chapter. Returns (generated, failed)."""
    chapter_id = _chapter_of(chapter_chunks[0]["chunk_id"]) if chapter_chunks else ""
    audio_out_dir = layout.chapter_audio_dir(chapter_id)
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    generated = 0
    failed = 0
    for chunk in chapter_chunks:
        result = await generate_chunk(
            chunk, client=client, audio_out_dir=audio_out_dir,
            overwrite=overwrite, dry_run=dry_run,
        )
        # Persist after each chunk so a crash never loses progress.
        atomic_write_json(manifest_path, manifest)
        if result == "generated":
            generated += 1
            ok(f"  [gen] {chunk['chunk_id']} → generated")
        elif result == "skipped_existing":
            ok(f"  [gen] {chunk['chunk_id']} → already exists")
        elif result == "skipped_empty":
            warn(f"  [gen] {chunk['chunk_id']} → empty text (skipped)")
        elif result == "dry_run":
            info(f"  [gen] {chunk['chunk_id']} → dry-run")
        else:  # failed
            failed += 1
            err(f"  [gen] {chunk['chunk_id']} → FAILED")
    return generated, failed


# ---------------------------------------------------------------------------
# Final stitch
# ---------------------------------------------------------------------------

def stitch_chapter(
    chapter_id: str,
    chunk_ids: list[str],
    *,
    layout: PrepLayout,
    batch_id: str,
    final_pass_idx: int,
) -> Optional[Path]:
    """Concat each chunk's best audio into <chapter_id>.mp3."""
    final_dir = layout.final_dir(batch_id, chapter_id)
    final_dir.mkdir(parents=True, exist_ok=True)
    out_mp3 = final_dir / f"{chapter_id}.mp3"

    inputs: list[Path] = []
    sources_used: dict[str, str] = {}
    chunks_detail: dict[str, dict] = {}
    for cid in chunk_ids:
        best = _best_audio_for_chunk(cid, layout=layout, batch_id=batch_id, pass_idx=final_pass_idx)
        # A patched render exists for this chunk iff _best_audio_for_chunk handed
        # back a .wav (it only ever returns the original chunk mp3 otherwise).
        patch_record = best.suffix.lower() == ".wav"
        ship_state, grades = ("none", {})
        if patch_record:
            ship_state, grades = _chunk_ship_state(
                cid, layout=layout, batch_id=batch_id, pass_idx=final_pass_idx)
            if ship_state != "verified":
                # S2 (Change C): never assemble an unverified patch into the final
                # mp3 — fall back to the audited pass0 original for this chunk.
                best = layout.audio_path(cid)
        if not best.exists():
            warn(f"  [stitch] missing audio for {cid}: {best}")
            continue
        inputs.append(best)
        source_in_mp3 = "patched" if best.suffix.lower() == ".wav" else "pass0"
        # Keep the legacy key vocabulary ("patched"/"original") for back-compat.
        sources_used[cid] = "patched" if source_in_mp3 == "patched" else "original"
        chunks_detail[cid] = {
            "source_in_mp3": source_in_mp3,
            "patch_record": patch_record,
            "ship_state": ship_state,
            "lane": _repair_lane(grades, ship_state),
            "grades": grades,
        }

    if not inputs:
        return None

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning"]
    for p in inputs:
        cmd.extend(["-i", str(p)])
    n = len(inputs)
    fc = "".join(f"[{i}:a]" for i in range(n)) + f"concat=n={n}:v=0:a=1[out]"
    cmd.extend([
        "-filter_complex", fc, "-map", "[out]",
        "-c:a", "libmp3lame", "-b:a", "128k", "-ar", "44100", "-ac", "1",
        str(out_mp3),
    ])
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        err(f"  [stitch] ffmpeg failed: {res.stderr[-400:]}")
        return None

    # Write an assembly sidecar so we can trace which version each chunk used.
    # S2 (Change C): record the three-state source + per-chunk ship_state and the
    # ship-integrity invariant (unverified_patches_in_final MUST be 0).
    patched_count = sum(1 for d in chunks_detail.values() if d["source_in_mp3"] == "patched")
    patch_record_count = sum(1 for d in chunks_detail.values() if d["patch_record"])
    unverified_in_final = sum(
        1 for d in chunks_detail.values()
        if d["source_in_mp3"] == "patched" and d["ship_state"] != "verified"
    )
    held_to_pass0 = sum(
        1 for d in chunks_detail.values()
        if d["patch_record"] and d["source_in_mp3"] != "patched"
    )
    sidecar = final_dir / f"{chapter_id}_assembly.json"
    sidecar.write_text(json.dumps({
        "chapter_id": chapter_id,
        "final_mp3": str(out_mp3),
        "chunks": sources_used,
        "chunks_detail": chunks_detail,
        "patched_count": patched_count,
        "patch_record_count": patch_record_count,
        "held_to_pass0": held_to_pass0,
        "unverified_patches_in_final": unverified_in_final,
    }, indent=2), encoding="utf-8")
    if unverified_in_final:
        warn(f"  [stitch] {chapter_id}: {unverified_in_final} unverified patch(es) reached the "
             f"final mp3 — S2-C invariant violated (expected 0)")

    return out_mp3


def probe_duration(audio: Path) -> float:
    if not audio.exists():
        return 0.0
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(audio)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return float(res.stdout.strip() or 0.0)
    except ValueError:
        return 0.0


def write_gate_plan(layout, batch_id: str, chapter_id: str, pass_idx: int,
                    issues_by_chunk: dict) -> Path:
    """Write a consolidated, inspectable repair plan for the gate.

    Summarizes the DETERMINISTIC proposal — per-chunk triage decisions and the
    dry-run patch operations (from each chunk's repair_plan.json) — and points at
    the transcripts/qa_report the decisions were derived from. No audio has been
    patched; this is what the operator inspects before applying.
    """
    repairs_root = layout.repairs_pass_dir(batch_id, chapter_id, pass_idx)
    gate_dir = repairs_root / "_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    head = [
        f"# Repair plan — {chapter_id} (pass {pass_idx})",
        "",
        "Deterministic proposal. **No audio has been patched.** Inspect the items",
        "below, then apply: re-run with `--auto-apply`, or run the",
        "`audiobook-audio-repair-executor` with `--execute` on the approved",
        "`qa_report.md` decisions. After applying, inspect the re-audit grades to",
        "confirm the pass succeeded.",
        "",
    ]
    body: list[str] = []
    total_ops = 0
    for cid in sorted(issues_by_chunk):
        cdir = repairs_root / cid
        body.append(f"## {cid}")
        body.append(f"- decisions + transcript diff: `{cdir / 'qa_report.md'}`")
        try:
            plan = json.loads((cdir / "repair_plan.json").read_text(encoding="utf-8"))
        except Exception:
            body.append("- (no repair_plan.json written)")
            body.append("")
            continue
        for iss in plan.get("issues", []):
            total_ops += 1
            strat = (iss.get("repair_strategy") or iss.get("strategy")
                     or iss.get("decision") or "?")
            rs, re_ = iss.get("range_start"), iss.get("range_end")
            rng = f" [{rs}–{re_}s]" if (rs is not None or re_ is not None) else ""
            txt = (iss.get("repair_text") or iss.get("expected_text") or "")[:80]
            body.append(f"  - `{iss.get('issue_id', '?')}` **{strat}**{rng} — {txt!r}")
        body.append("")
    head.append(f"_Total planned operations: {total_ops}_")
    head.append("")
    (gate_dir / "gate_plan.md").write_text("\n".join(head + body), encoding="utf-8")
    return gate_dir


# ---------------------------------------------------------------------------
# Per-chapter orchestration
# ---------------------------------------------------------------------------

async def process_chapter(
    chapter_id: str,
    *,
    manifest: dict,
    manifest_path: Path,
    layout: PrepLayout,
    batch_id: str,
    client: SpeechifyClient,
    speechify_config_path: Path,
    max_repair_passes: int,
    whisper_model: str,
    triage_mode: str,
    second_pass_audit: bool,
    overwrite_gen: bool,
    dry_run: bool,
    do_stitch: bool,
    transcripts_dir: Optional[Path] = None,
    generate_only: bool = False,
    judge_model: str = "sonnet",
    use_llm_judge: bool = True,
    skip_generation: bool = False,
    auto_apply: bool = False,
    holistic_review_enabled: bool = False,
) -> ChapterResult:
    started = now_iso()
    t0 = time.monotonic()

    chapter_chunks = chunks_for_chapter(manifest, chapter_id)
    chunk_ids = [c["chunk_id"] for c in chapter_chunks]
    result = ChapterResult(
        chapter_id=chapter_id, batch_id=batch_id, started_at=started,
        chunk_count=len(chunk_ids),
    )

    if not chunk_ids:
        result.status = "failed"
        result.failure_reason = "No chunks for this chapter in manifest"
        result.ended_at = now_iso()
        return result

    info(f"\n=== Chapter {chapter_id} ({len(chunk_ids)} chunks) ===")
    chapter_root = layout.chapter_dir(batch_id, chapter_id)
    chapter_root.mkdir(parents=True, exist_ok=True)

    # 1. Generate (skipped in the pipelined flow, where a shared 5-wide worker
    #    pool already generated every chunk before this chapter was enqueued).
    if skip_generation:
        gen = sum(1 for cid in chunk_ids if layout.audio_path(cid).exists())
        result.chunks_generated = gen
        result.chunks_generation_failed = len(chunk_ids) - gen
    else:
        info(f"[{chapter_id}] Generating…")
        gen, gen_fail = await generate_chapter(
            chapter_chunks, manifest=manifest, manifest_path=manifest_path,
            layout=layout, client=client, overwrite=overwrite_gen, dry_run=dry_run,
        )
        result.chunks_generated = gen
        result.chunks_generation_failed = gen_fail
        if gen_fail and gen_fail / max(1, len(chunk_ids)) > 0.30:
            result.status = "failed"
            result.failure_reason = f"{gen_fail}/{len(chunk_ids)} chunks failed generation"
            result.ended_at = now_iso()
            result.elapsed_seconds = round(time.monotonic() - t0, 2)
            return result

    # --generate-only: stop after first-pass audio so the user can run the
    # two-machine transcription round-trip (split_shards → workers → commit),
    # then re-run with --transcripts-dir to drive audit→repair→stitch.
    if generate_only:
        result.status = "generated"
        result.ended_at = now_iso()
        result.elapsed_seconds = round(time.monotonic() - t0, 2)
        info(f"[{chapter_id}] Generated {gen} chunk(s); stopping (--generate-only). "
             f"Next: split_shards.py, transcribe on each machine, then re-run with "
             f"--transcripts-dir.")
        return result

    # 2..N. Audit and repair loop
    audit_reports: list[Optional[dict]] = []
    for pass_idx in range(max_repair_passes + 1):
        info(f"\n[{chapter_id}] --- Pass {pass_idx} ---")
        source_dir, audio_dir = stage_pass_audio(
            chapter_id, chunk_ids,
            layout=layout, batch_id=batch_id, pass_idx=pass_idx,
        )
        audit_out = layout.audit_pass_dir(batch_id, chapter_id, pass_idx)
        report = run_audit(
            source_dir, audio_dir, audit_out,
            whisper_model=whisper_model,
            second_pass=second_pass_audit,
            dry_run=dry_run,
            # Use the precomputed large-v3 transcripts for the FIRST audit pass
            # only; re-audits run on freshly-patched audio and must transcribe.
            transcripts_dir=transcripts_dir if pass_idx == 0 else None,
        )
        audit_reports.append(report)
        counts = issue_counts_from_audit(report) if report else IssueCounts()
        pr = PassResult(pass_idx=pass_idx, audit_counts=counts)

        # Final pass = audit only, no repair
        if pass_idx == max_repair_passes:
            result.passes.append(pr)
            result.final_audit = counts
            break

        # Triage + repair
        if report:
            issues_by_chunk: dict[str, list[dict]] = {}
            raw_by_id: dict[str, dict] = {}
            for chunk in report.get("chunks", []):
                cid = chunk.get("chunk_id")
                if not cid:
                    continue
                for iss in chunk.get("issues", []):
                    raw_by_id[iss.get("issue_id", "")] = iss
                    issues_by_chunk.setdefault(cid, []).append(iss)

            # Holistic LLM review (autonomous/auto-apply only): ONE reviewer pass over
            # the whole chapter's flags decides approve (real audio defect) vs ignore
            # (Whisper artifact — respelled name, hyphenation, spelling variant,
            # homophone). If the reviewer is unavailable/unauthed we do NOT
            # blind-regenerate (proven to regress on artifact-heavy chapters) — we
            # SKIP repairs and leave the flagged chunks reported for review.
            approvals: dict[str, dict] = {}
            reviewer_ran = False
            skip_repairs = False
            if holistic_review_enabled and auto_apply and not dry_run and raw_by_id:
                approvals = review_chapter(
                    chapter_id,
                    [raw_by_id[k] for k in raw_by_id if k],
                    ReviewConfig(model=judge_model),
                )
                reviewer_ran = any(v.get("source") == "llm" for v in approvals.values())
                if not reviewer_ran:
                    skip_repairs = True
                    warn(f"[{chapter_id}] LLM reviewer unavailable — SKIPPING repairs "
                         f"(autonomous safety). Flagged chunks left for review; log the "
                         f"claude CLI in (or set ANTHROPIC_API_KEY) for unattended review.")
                else:
                    napp = sum(1 for v in approvals.values() if v.get("approve"))
                    info(f"[{chapter_id}] holistic review: {napp}/{len(approvals)} flag(s) "
                         f"approved for patching, {len(approvals) - napp} ignored as artifacts")

            actionable_total = 0
            deferred_total = 0
            repairs_attempted = 0
            repairs_succeeded = 0
            grade_tally: dict[str, int] = defaultdict(int)

            for cid, issues in ([] if skip_repairs else issues_by_chunk.items()):
                decisions = triage_chunk_issues(issues, cid, aggressiveness=triage_mode)
                # When the reviewer ran, demote any actionable decision it did NOT
                # approve to needs_review, so only LLM-approved sentences get patched.
                if reviewer_ran:
                    for d in decisions:
                        if d.is_actionable() and not approvals.get(d.issue_id, {}).get("approve", False):
                            d.decision = "needs_review"
                            d.patch_strategy = ""
                            d.notes = ((d.notes + " | ") if d.notes else "") + \
                                "LLM review: ignore — " + (approvals.get(d.issue_id, {}).get("reason") or "artifact")
                actionable_total += sum(1 for d in decisions if d.is_actionable())
                deferred_total += sum(1 for d in decisions if not d.is_actionable())

                qa_md = build_qa_report_md(
                    cid,
                    audio_path=audio_dir / f"{cid}.mp3",
                    decisions=decisions,
                    raw_issues_by_id=raw_by_id,
                )
                if not qa_md:
                    continue

                repair_chunk_dir = layout.repairs_pass_dir(batch_id, chapter_id, pass_idx + 1) / cid
                repair_chunk_dir.mkdir(parents=True, exist_ok=True)
                qa_path = repair_chunk_dir / "qa_report.md"
                qa_path.write_text(qa_md, encoding="utf-8")

                source_txt = layout.chunks_source_dir / f"{cid}.txt"
                audio_in  = audio_dir / f"{cid}.mp3"
                if not source_txt.exists() or not audio_in.exists():
                    warn(f"  [{cid}] missing source or staged audio — skipping repair")
                    continue

                repairs_attempted += 1
                rc, tail, rep_json = run_repair_for_chunk(
                    chunk_id=cid,
                    qa_report_path=qa_path,
                    source_text_path=source_txt,
                    audio_path=audio_in,
                    out_dir=repair_chunk_dir,
                    manifest_path=manifest_path,
                    speechify_config=speechify_config_path,
                    whisper_model=whisper_model,
                    # GATE: without --auto-apply we run the repair as a dry-run so
                    # it produces the deterministic plan (repair_plan.json) without
                    # patching any audio. The operator inspects, then applies. In
                    # holistic mode we additionally require that the LLM reviewer ran
                    # (only approved issues remain actionable by here).
                    execute=(not dry_run) and auto_apply and (reviewer_ran or not holistic_review_enabled),
                    voice=client.voice_id,
                    model=client.model,
                    judge_model=judge_model,
                    use_llm_judge=use_llm_judge,
                )
                patched_exists = any((repair_chunk_dir / "patched").glob("*_repaired_v*.wav"))
                if rc == 0 or patched_exists:
                    repairs_succeeded += 1
                    for g, n in collect_grades_from_repair(rep_json).items():
                        grade_tally[g] += n
                    ok(f"  [repair] {cid} → OK ({len(rep_json.get('issues') or [])} issues)")
                else:
                    err(f"  [repair] {cid} → FAILED rc={rc}\n      {tail}")

            pr.actionable_decisions = actionable_total
            pr.deferred_decisions = deferred_total
            pr.repairs_attempted = repairs_attempted
            pr.repairs_succeeded = repairs_succeeded
            pr.repair_grades = dict(grade_tally)

            # Reviewer unavailable in holistic mode → no patching happened and the
            # next pass would only re-audit unchanged audio. Stop the pass loop and
            # leave the flagged chunks reported for review.
            if skip_repairs:
                result.passes.append(pr)
                result.final_audit = counts
                break

            # GATE: with the deterministic plan now written (per-chunk qa_report.md
            # + dry-run repair_plan.json), stop here for inspection unless the
            # operator opted into --auto-apply. The plan was NOT applied.
            if not auto_apply and not dry_run and actionable_total > 0:
                gate_dir = write_gate_plan(
                    layout, batch_id, chapter_id, pass_idx + 1, issues_by_chunk,
                )
                result.passes.append(pr)
                result.status = "awaiting_inspection"
                result.gate_dir = str(gate_dir)
                result.ended_at = now_iso()
                result.elapsed_seconds = round(time.monotonic() - t0, 2)
                warn(f"[{chapter_id}] {actionable_total} repair(s) PLANNED, not applied. "
                     f"Inspect the deterministic plan, then apply: {gate_dir}")
                return result
        result.passes.append(pr)

    # Collect deferred issues from the FINAL audit so the report tells the user
    # exactly what's left for human listen.
    final_report = audit_reports[-1] if audit_reports else None
    if final_report:
        for chunk in final_report.get("chunks", []):
            cid = chunk.get("chunk_id")
            if not cid:
                continue
            decisions = triage_chunk_issues(
                chunk.get("issues", []), cid, aggressiveness=triage_mode,
            )
            for d in decisions:
                if not d.is_actionable():
                    result.deferred_issues.append({
                        "chunk_id": cid,
                        "issue_id": d.issue_id,
                        "issue_type": d.issue_type,
                        "severity": d.severity,
                        "confidence": d.confidence,
                        "notes": d.notes,
                    })

    # Stitch
    if do_stitch and not dry_run:
        info(f"\n[{chapter_id}] Stitching…")
        out_mp3 = stitch_chapter(
            chapter_id, chunk_ids,
            layout=layout, batch_id=batch_id, final_pass_idx=max_repair_passes,
        )
        if out_mp3:
            result.final_mp3_path = str(out_mp3)
            result.duration_seconds = probe_duration(out_mp3)
            # Patched count = number of chunks whose best version is a WAV
            patched = 0
            for cid in chunk_ids:
                best = _best_audio_for_chunk(cid, layout=layout, batch_id=batch_id,
                                             pass_idx=max_repair_passes)
                if best.suffix.lower() == ".wav":
                    patched += 1
            result.chunks_patched = patched
        else:
            result.failure_reason = "Stitching failed"

    result.ended_at = now_iso()
    result.elapsed_seconds = round(time.monotonic() - t0, 2)
    result.status = derive_status(result).lower()
    return result


# ---------------------------------------------------------------------------
# Resume ledger
#
# A per-chapter completion record at <prep_root>/audit_state.json, written the
# moment each chapter finishes audit+repair+stitch. On restart, chapters already
# marked done are SKIPPED, so a run advances PAST a crash point instead of
# re-auditing from ch00 and re-crashing on the same early chapters every time.
# Combined with the supervisor, the book completes across as many restarts as it
# takes a native crash to be survived.
# ---------------------------------------------------------------------------

_DONE_STATUSES = {"good", "needs_review", "skipped", "awaiting_inspection", "generated"}


def _ledger_path(layout: PrepLayout) -> Path:
    return layout.prep_root / "audit_state.json"


def load_audit_ledger(layout: PrepLayout) -> dict:
    p = _ledger_path(layout)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("chapters"), dict):
                return d
        except Exception:  # noqa: BLE001
            pass
    return {"chapters": {}}


def chapter_is_done(ledger: dict, cid: str) -> bool:
    entry = ledger.get("chapters", {}).get(cid)
    return bool(entry) and entry.get("status") in _DONE_STATUSES


def record_chapter_done(layout: PrepLayout, cr: ChapterResult) -> None:
    """Persist a chapter's completion to the resume ledger (best-effort)."""
    led = load_audit_ledger(layout)
    led["chapters"][cr.chapter_id] = {
        "status": cr.status,
        "batch_id": cr.batch_id,
        "final_mp3": cr.final_mp3_path,
        "chunks_patched": cr.chunks_patched,
        "completed_at": now_iso(),
    }
    try:
        atomic_write_json(_ledger_path(layout), led)
    except Exception as e:  # noqa: BLE001
        err(f"[ledger] failed to record {cr.chapter_id}: {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------

async def run_batch(
    *,
    layout: PrepLayout,
    chapter_ids: list[str],
    client: SpeechifyClient,
    speechify_config_path: Path,
    max_repair_passes: int,
    whisper_model: str,
    triage_mode: str,
    second_pass_audit: bool,
    overwrite_gen: bool,
    dry_run: bool,
    do_stitch: bool,
    force: bool,
    gen_concurrency: int = 5,
    auto_apply: bool = False,
    holistic_review_enabled: bool = False,
    parallel_chapters: int = 1,
    transcripts_dir: Optional[Path] = None,
    generate_only: bool = False,
    judge_model: str = "sonnet",
    use_llm_judge: bool = True,
) -> int:
    manifest = load_manifest(layout.manifest_path)
    batch_id = make_batch_id(chapter_ids)
    info(f"\n==========================================")
    info(f"Batch ID: {batch_id}")
    info(f"Chapters: {chapter_ids}")
    info(f"Triage:   {triage_mode}")
    info(f"Passes:   {max_repair_passes}")
    info(f"Mode:     {'DRY-RUN' if dry_run else 'EXECUTE'}")
    info(f"==========================================")

    batch = BatchResult(batch_id=batch_id, started_at=now_iso(),
                        chapter_ids=chapter_ids)
    batch_t0 = time.monotonic()
    batch_dir = layout.batch_dir(batch_id)
    batch_dir.mkdir(parents=True, exist_ok=True)

    # Pipelined flow: a shared pool of `gen_concurrency` Speechify workers
    # generates EVERY chunk across the batch (one chunk per request); as soon as a
    # chapter's chunks are all generated it is queued, and a single serial audit
    # consumer trails behind — auditing (and gated-repairing) each chapter while
    # generation races ahead on later chapters. The audit consumer runs in a
    # worker thread so its blocking Whisper/ffmpeg subprocesses don't stall the
    # generation workers on the event loop ("one connection left open for audit").
    info(f"Generation: {gen_concurrency} workers · Apply: "
         f"{'AUTO' if auto_apply else 'GATED (inspect before patch)'}")

    ledger = load_audit_ledger(layout)
    ledger_skipped = 0
    chapter_chunk_map: dict[str, list[dict]] = {}
    results_map: dict[str, ChapterResult] = {}
    for cid in chapter_ids:
        # Resume: a chapter already completed in a PRIOR run (any batch) is skipped
        # so a restart advances past it instead of re-auditing from the start.
        if chapter_is_done(ledger, cid) and not force:
            entry = ledger["chapters"][cid]
            ledger_skipped += 1
            results_map[cid] = ChapterResult(
                chapter_id=cid, batch_id=entry.get("batch_id", batch_id),
                started_at=now_iso(), ended_at=now_iso(), status="skipped",
                final_mp3_path=entry.get("final_mp3", ""),
                chunks_patched=entry.get("chunks_patched", 0))
            continue
        existing_final = layout.final_dir(batch_id, cid) / f"{cid}.mp3"
        if existing_final.exists() and not force:
            info(f"[{cid}] Already has final/{cid}.mp3 — skipping (use --force).")
            results_map[cid] = ChapterResult(
                chapter_id=cid, batch_id=batch_id,
                started_at=now_iso(), ended_at=now_iso(), status="skipped")
            continue
        chapter_chunk_map[cid] = chunks_for_chapter(manifest, cid)

    if ledger_skipped:
        info(f"[resume] {ledger_skipped} chapter(s) already done (ledger) — skipping; "
             f"{len([c for c in chapter_ids if c in chapter_chunk_map])} to process.")

    active_chapters = [cid for cid in chapter_ids if cid in chapter_chunk_map]
    audit_q: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
    remaining = {cid: len(chapter_chunk_map[cid]) for cid in active_chapters}
    work = [(cid, ch) for cid in active_chapters for ch in chapter_chunk_map[cid]]
    work_iter = iter(work)
    manifest_lock = asyncio.Lock()
    gen_sem = asyncio.Semaphore(max(1, gen_concurrency))

    async def _gen_worker() -> None:
        while True:
            try:
                cid, chunk = next(work_iter)
            except StopIteration:
                return
            # Log-and-continue: a failure on one chunk (synthesis, disk I/O, or a
            # manifest-write lock race) must never kill the worker — otherwise the
            # pool silently drains 5→4→3→… over a long run. We always reach the
            # bookkeeping below so the chapter still completes and queues for audit.
            chunk_id = chunk.get("chunk_id", "?")
            try:
                async with gen_sem:
                    await generate_chunk(
                        chunk, client=client,
                        audio_out_dir=layout.chapter_audio_dir(_chapter_of(chunk_id)),
                        overwrite=overwrite_gen, dry_run=dry_run,
                    )
            except Exception as e:  # noqa: BLE001
                err(f"[{cid}] gen worker error on {chunk_id}: {type(e).__name__}: {e}")
            async with manifest_lock:
                try:
                    # Async variant: serializes synchronously (atomic w.r.t. other
                    # coroutines mutating the manifest) but uses await asyncio.sleep
                    # for the Windows lock-race retry, so a contended swap no longer
                    # freezes the whole event loop and stalls every other worker.
                    await atomic_write_json_async(layout.manifest_path, manifest)
                except Exception as e:  # noqa: BLE001
                    err(f"[{cid}] manifest write failed on {chunk_id} (continuing): {type(e).__name__}: {e}")
                remaining[cid] -= 1
                if remaining[cid] == 0:
                    info(f"[{cid}] generated ({len(chapter_chunk_map[cid])} chunks) → queued for audit")
                    await audit_q.put(cid)

    async def _generation_phase() -> None:
        if active_chapters:
            info(f"[gen] {len(work)} chunk(s) across {len(active_chapters)} chapter(s)")
            await asyncio.gather(*(_gen_worker() for _ in range(max(1, gen_concurrency))))
        await audit_q.put(None)  # sentinel: generation finished

    def _audit_one_blocking(cid: str) -> ChapterResult:
        # Runs in a worker thread; process_chapter only does sync subprocess work
        # here (skip_generation=True), so a private event loop is fine.
        return asyncio.run(process_chapter(
            cid,
            manifest=manifest, manifest_path=layout.manifest_path,
            layout=layout, batch_id=batch_id, client=client,
            speechify_config_path=speechify_config_path,
            max_repair_passes=max_repair_passes, whisper_model=whisper_model,
            triage_mode=triage_mode, second_pass_audit=second_pass_audit,
            overwrite_gen=overwrite_gen, dry_run=dry_run, do_stitch=do_stitch,
            transcripts_dir=transcripts_dir, generate_only=False,
            judge_model=judge_model, use_llm_judge=use_llm_judge,
            skip_generation=True, auto_apply=auto_apply,
            holistic_review_enabled=holistic_review_enabled,
        ))

    async def _audit_phase() -> None:
        while True:
            cid = await audit_q.get()
            if cid is None:
                break
            if generate_only:
                gen = sum(1 for c in chapter_chunk_map[cid]
                          if layout.audio_path(c['chunk_id']).exists())
                results_map[cid] = ChapterResult(
                    chapter_id=cid, batch_id=batch_id, started_at=now_iso(),
                    ended_at=now_iso(), chunk_count=len(chapter_chunk_map[cid]),
                    chunks_generated=gen, status="generated")
                continue
            # Per-chapter retry: a soft failure (audit subprocess crashed → None
            # report, or a transient exception) gets one more attempt with a brief
            # GPU cooldown before the chapter is marked failed and we move on. One
            # bad chapter must never stop the batch. (A *native* parent crash can't
            # be caught here — that path is covered by the resume ledger + the
            # supervisor, which re-launch and skip this chapter once it's done.)
            cr: Optional[ChapterResult] = None
            for attempt in range(2):
                try:
                    cr = await asyncio.to_thread(_audit_one_blocking, cid)
                    if cr.status != "failed":
                        break
                    err(f"[{cid}] audit attempt {attempt + 1} failed: {cr.failure_reason}")
                except Exception as e:  # noqa: BLE001
                    err(f"[{cid}] audit attempt {attempt + 1} raised {type(e).__name__}: {e}")
                    cr = ChapterResult(
                        chapter_id=cid, batch_id=batch_id, started_at=now_iso(),
                        ended_at=now_iso(), status="failed",
                        failure_reason=f"{type(e).__name__}: {e}")
                if attempt == 0:
                    await asyncio.sleep(3)  # let the GPU settle before retrying
            results_map[cid] = cr
            # Record completion to the resume ledger so a later restart skips it.
            if cr is not None and cr.status != "failed":
                record_chapter_done(layout, cr)

    try:
        await asyncio.gather(_generation_phase(), _audit_phase())
        results = [results_map[cid] for cid in chapter_ids if cid in results_map]

        for cr in results:
            batch.chapters.append(cr)

            # Per-chapter report
            cid = cr.chapter_id
            try:
                if not dry_run:
                    rpt_path = layout.final_dir(batch_id, cid) / f"{cid}_run_report.md"
                    rpt_path.parent.mkdir(parents=True, exist_ok=True)
                    rpt_path.write_text(render_chapter_report(cr), encoding="utf-8")
                    log_path = layout.chapter_dir(batch_id, cid) / "run_log.json"
                    atomic_write_json(log_path, cr)
                    info(f"[{cid}] Report → {rpt_path}")
            except Exception as e:  # noqa: BLE001
                err(f"[{cid}] Report render failed: {e}")
    finally:
        await client.close()

    batch.ended_at = now_iso()
    batch.elapsed_seconds = round(time.monotonic() - batch_t0, 2)

    # Batch summary
    if not dry_run:
        summary_md = render_batch_summary(batch.chapters, batch_id)
        (batch_dir / "batch_summary.md").write_text(summary_md, encoding="utf-8")
        atomic_write_json(batch_dir / "batch_log.json", batch)

    # Console summary
    info("\n" + "=" * 60)
    info(f"Batch complete in {batch.elapsed_seconds:.1f}s")
    for cr in batch.chapters:
        marker = {
            "good": "OK", "needs_review": "REVIEW",
            "failed": "FAIL", "skipped": "SKIP", "in_progress": "??",
            "awaiting_inspection": "GATED", "generated": "GEN",
        }.get(cr.status, cr.status.upper())
        info(f"  {cr.chapter_id:<10} {marker:<8} chunks={cr.chunk_count} "
             f"patched={cr.chunks_patched} duration={cr.duration_seconds/60:.1f}min")
    info(f"  batch_summary: {batch_dir / 'batch_summary.md'}")
    info("=" * 60)

    failed = sum(1 for cr in batch.chapters if cr.status == "failed")
    return 0 if failed == 0 else 2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="batch_pipeline.py",
                                description="Per-chapter audiobook orchestrator.")
    p.add_argument("--prep-root", type=Path, default=DEFAULT_PREP_ROOT,
                   help=f"Directory containing chunk_manifest.json and chunks/. "
                        f"Default: {DEFAULT_PREP_ROOT} (the current simba-3.0 prep).")
    p.add_argument("--chapters", default=None,
                   help="Comma-separated chapter IDs (e.g. ch07,ch08,ch09).")
    p.add_argument("--batch-size", type=int, default=5,
                   help="When --chapters is not set, pick the next N unprocessed chapters.")
    p.add_argument("--start-after", default=None,
                   help="When auto-picking, start after this chapter ID.")
    p.add_argument("--max-repair-passes", type=int, default=2,
                   help="Number of audit→repair passes per chapter (default 2).")
    p.add_argument("--gen-concurrency", type=int, default=5,
                   help="How many Speechify generations run at once, one chunk per "
                        "request (default 5). A shared worker pool generates every "
                        "chunk across the batch; as each chapter finishes it is queued "
                        "and a single serial audit consumer trails behind, running in a "
                        "thread so it doesn't stall generation.")
    p.add_argument("--auto-apply", action="store_true",
                   help="Apply repairs automatically. OFF by default (GATED): the "
                        "orchestrator writes the deterministic repair plan and stops so "
                        "you inspect it before any audio is patched, and inspect the "
                        "re-audit grades before accepting the pass. Use only for trusted "
                        "bulk runs.")
    p.add_argument("--parallel-chapters", type=int, default=1,
                   help="Deprecated / no-op under the pipelined flow (kept for "
                        "compatibility). Generation concurrency is set by "
                        "--gen-concurrency; audit always trails serially.")
    p.add_argument("--triage", choices=("conservative", "aggressive", "strict"), default="aggressive",
                   help="Triage strictness (default aggressive). 'strict' patches EVERY "
                        "flagged sentence that has a measured audio span, via replace_span "
                        "(safe — can't duplicate; the LLM judge vetoes already-present lines). "
                        "Use with --auto-apply, or via --autonomous.")
    p.add_argument("--autonomous", action="store_true",
                   help="Fully autonomous patching: implies --triage strict and --auto-apply, "
                        "so every flagged sentence is patched without stopping at the gate. The "
                        "LLM judge + A–F grading self-verify each patch; only judge-vetoed or "
                        "grade-D/F repairs are surfaced for a human. This is the 'patch all "
                        "flagged' mode.")
    p.add_argument("--whisper-model", default="large-v3",
                   help="Whisper model for inline audit/repair validation (default large-v3). "
                        "The first-pass large-v3 comparison comes from --transcripts-dir; "
                        "this model is used for re-audits of freshly-patched audio.")
    p.add_argument("--generate-only", action="store_true",
                   help="Generate every chapter's first-pass audio, then STOP (no audit/repair). "
                        "Use before the two-machine transcription round-trip: commit the audio, "
                        "run split_shards.py, transcribe on each machine, commit transcripts.")
    p.add_argument("--transcripts-dir", type=Path, default=None,
                   help="Consume precomputed large-v3 transcripts (from transcribe_worker.py) for "
                        "the first audit pass instead of transcribing inline. This is the resume "
                        "step after --generate-only + the two-machine transcription.")
    p.add_argument("--no-llm-judge", action="store_true",
                   help="Disable the LLM repair judge (pre-patch veto + post-patch verdict). "
                        "By default it runs via the repair machine's Claude Code login (no API key).")
    p.add_argument("--judge-model", default="sonnet",
                   help="LLM judge model alias (default sonnet; opus | haiku also valid).")
    p.add_argument("--single-pass-audit", action="store_true",
                   help="Disable the consensus second Whisper pass on each audit "
                        "(default: 2-pass consensus enabled).")
    p.add_argument("--voice", default=None, help="Speechify voice id override.")
    p.add_argument("--speechify-config", type=Path, default=None,
                   help="Path to speechify_config.json (default: <prep-root>/speechify_config.json).")
    p.add_argument("--token", default=None,
                   help="Speechify API token (env $SPEECHIFY_API_KEY also works).")
    p.add_argument("--force", action="store_true",
                   help="Re-run chapters even if a final mp3 already exists.")
    p.add_argument("--overwrite-gen", action="store_true",
                   help="Re-generate per-chunk MP3s even if they exist.")
    p.add_argument("--dry-run", action="store_true",
                   help="Plan only — no Speechify calls, no Whisper, no patching.")
    p.add_argument("--no-stitch", action="store_true",
                   help="Skip final chapter MP3 assembly (debug).")
    p.add_argument("--skip-pronunciation-check", action="store_true",
                   help=("Bypass the preflight check that the chunk_manifest was built "
                         "with a pronunciation guide. Use only when you've intentionally "
                         "decided the manuscript needs no narrator pronunciation overrides."))
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    # Validate paths
    layout = PrepLayout(args.prep_root)
    if not layout.manifest_path.exists():
        err(f"Manifest not found: {layout.manifest_path}")
        return 2
    if not AUDIT_SCRIPT.exists():
        err(f"Audit script not found at {AUDIT_SCRIPT}")
        return 2
    if not REPAIR_SCRIPT.exists():
        err(f"Repair executor not found at {REPAIR_SCRIPT}")
        return 2

    speechify_config_path = args.speechify_config or layout.speechify_config
    cfg = load_config(speechify_config_path)
    token = "" if args.dry_run else resolve_token(args.token, speechify_config_path)
    voice = args.voice or cfg.get("voice_id") or "john-rhys-davies"
    model = cfg.get("model") or "simba-english"
    language = cfg.get("language") or "en-US"
    url = cfg.get("url") or "https://api.speechify.ai/v1/audio/speech"
    request_delay = float(cfg.get("request_delay") or 15.0)
    timeout = float(cfg.get("timeout") or 180.0)

    # Pick chapters
    manifest = load_manifest(layout.manifest_path)

    # Preflight: confirm the manifest was built with pronunciation substitution.
    # The chunker writes settings.pronunciation_guide_loaded; older manifests lack
    # the key entirely. Either case means chunk text is the raw manuscript form,
    # which Speechify will read literally — wrong for proper nouns like "Asmodeus"
    # or "Hazirawn" where the author wants a specific phoneticization.
    if not args.skip_pronunciation_check:
        settings = manifest.get("settings") or {}
        guide_loaded = settings.get("pronunciation_guide_loaded")
        guide_path = settings.get("pronunciation_guide_path")
        rules_loaded = settings.get("pronunciation_rules_loaded", 0)
        if not guide_loaded:
            err("Preflight FAILED: manifest was not built with a pronunciation guide.")
            err(f"  Manifest: {layout.manifest_path}")
            if "pronunciation_guide_loaded" not in settings:
                err("  This is an older manifest (no pronunciation_guide_loaded field).")
                err("  Re-run the chunker (audiobook-text-prep-chunker) with a guide before generating audio.")
            else:
                err("  The chunker ran but no guide was found or all rules were skipped.")
            err("")
            err("  Fix: re-run the chunker with either:")
            err("    --pronunciation-guide /path/to/narrator-pronunciation-guide.md")
            err("  or place a narrator-pronunciation-guide.md in the manuscript repo so")
            err("  auto-discovery finds it.")
            err("")
            err("  Bypass: pass --skip-pronunciation-check (only if you've confirmed the")
            err("  manuscript needs no narrator pronunciation overrides).")
            return 2
        else:
            info(f"Pronunciation guide: {guide_path} ({rules_loaded} rule(s) loaded).")

    explicit = None
    if args.chapters:
        explicit = [c.strip() for c in args.chapters.split(",") if c.strip()]
    chapter_ids = pick_chapters(
        manifest, layout,
        explicit=explicit, batch_size=args.batch_size, start_after=args.start_after,
    )
    if not chapter_ids:
        info("No chapters to process. (Either none unprocessed, or filter excluded all.)")
        return 0

    # Speechify client (token is a dummy in dry-run mode; we won't call out)
    client = SpeechifyClient(
        token=token or "dry-run-no-token",
        url=url, voice_id=voice, model=model, language=language,
        timeout=timeout, request_delay=request_delay,
    )

    # --autonomous is the "patch all flagged, no human stop" mode: strict triage
    # (every flagged sentence with a span → replace_span) + auto-apply, with the
    # LLM judge + grading as the autonomous safety net.
    triage_mode = "strict" if args.autonomous else args.triage
    auto_apply = args.auto_apply or args.autonomous

    try:
        return asyncio.run(run_batch(
            layout=layout,
            chapter_ids=chapter_ids,
            client=client,
            speechify_config_path=speechify_config_path,
            max_repair_passes=args.max_repair_passes,
            whisper_model=args.whisper_model,
            triage_mode=triage_mode,
            second_pass_audit=not args.single_pass_audit,
            overwrite_gen=args.overwrite_gen,
            dry_run=args.dry_run,
            do_stitch=not args.no_stitch,
            force=args.force,
            gen_concurrency=args.gen_concurrency,
            auto_apply=auto_apply,
            holistic_review_enabled=args.autonomous,
            parallel_chapters=args.parallel_chapters,
            transcripts_dir=args.transcripts_dir,
            generate_only=args.generate_only,
            judge_model=args.judge_model,
            use_llm_judge=not args.no_llm_judge,
        ))
    except KeyboardInterrupt:
        err("Interrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
