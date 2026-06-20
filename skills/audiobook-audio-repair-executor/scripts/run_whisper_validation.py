#!/usr/bin/env python3
"""
run_whisper_validation.py

After patch_audio.py builds a repaired chapter, run Whisper on it (and on
focused windows around each repair) so the grader has fresh transcript data to
score against.

Falls back gracefully when Whisper isn't installed: the issues that were
patched but unvalidated get the status `patched_unvalidated` and a warning,
rather than the run failing.

Two transcripts are produced per repair:
    1. Full repaired chapter transcript (one per run)
    2. Per-issue "focused window" transcript: 15-30s before the repair, the
       repair itself, and 15-30s after.

The focused windows are what the grader cares about most — they're where we
can confidently see whether the repair landed in the right place and didn't
disrupt the surrounding narration.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from _common import (
    RepairIssue, OutputLayout,
    have_ffmpeg, probe_audio, read_json, write_json,
    info, warn, err, now_iso,
)


DEFAULT_MODEL = "large-v3"
WINDOW_PRE = 20.0   # seconds of context before the repair
WINDOW_POST = 20.0  # seconds of context after


def _enable_cuda_dlls() -> None:
    """Put the pip-installed NVIDIA CUDA libs on the Windows DLL search path.

    faster-whisper/ctranslate2 load cublas/cudnn/cudart by name; on Windows the
    nvidia-*-cu12 wheels drop those DLLs under site-packages/nvidia/*/bin, which
    is NOT on PATH by default — so without this the model silently falls back to
    CPU (very slow). No-op off Windows or when the wheels aren't installed.
    """
    if sys.platform != "win32":
        return
    import os
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
        roots = list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    except Exception:
        roots = []
    for root in roots:
        for sub in ("cuda_runtime", "cublas", "cudnn"):
            d = os.path.join(root, sub, "bin")
            if os.path.isdir(d):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass


_enable_cuda_dlls()


def _import_whisper():
    """Try faster-whisper first (fast on CPU), fall back to openai-whisper."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
        return ("faster", WhisperModel)
    except ImportError:
        pass
    try:
        import whisper  # type: ignore
        return ("openai", whisper)
    except ImportError:
        return ("none", None)


def transcribe(audio_path: Path, model_name: str = DEFAULT_MODEL) -> dict:
    """Transcribe a file. Returns:
        {
            "engine": "faster" | "openai",
            "model": str,
            "text": "...",
            "segments": [
                {"start": float, "end": float, "text": "..."}, ...
            ],
        }
    Raises RuntimeError if no whisper engine is importable.
    """
    engine, mod = _import_whisper()
    if engine == "none":
        raise RuntimeError(
            "No Whisper engine importable. Install with: "
            "pip install faster-whisper (preferred) OR pip install openai-whisper"
        )

    if engine == "faster":
        # faster-whisper API
        model = mod(model_name, device="auto", compute_type="auto")  # type: ignore[call-arg]
        segments, _info = model.transcribe(str(audio_path), language="en")
        segs = []
        full = []
        for s in segments:
            segs.append({"start": float(s.start), "end": float(s.end),
                         "text": s.text.strip()})
            full.append(s.text)
        return {
            "engine": "faster",
            "model": model_name,
            "text": " ".join(full).strip(),
            "segments": segs,
        }

    # openai-whisper
    model = mod.load_model(model_name)  # type: ignore[attr-defined]
    result = model.transcribe(str(audio_path), language="en", verbose=False)
    segs = []
    for s in result.get("segments", []):
        segs.append({"start": float(s["start"]), "end": float(s["end"]),
                     "text": s["text"].strip()})
    return {
        "engine": "openai",
        "model": model_name,
        "text": result.get("text", "").strip(),
        "segments": segs,
    }


def _extract_window(src: Path, start: float, end: float, dst: Path,
                    sample_rate: int, channels: int) -> None:
    if not have_ffmpeg():
        raise RuntimeError("ffmpeg required for window extraction")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(0.0, start):.3f}",
        "-to", f"{end:.3f}",
        "-i", str(src),
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def validate_repairs(
    patched_audio: Path,
    issues: list[RepairIssue],
    layout: OutputLayout,
    chapter_id: str,
    model_name: str = DEFAULT_MODEL,
    alignment: dict | None = None,
) -> tuple[Path | None, list[RepairIssue], list[str]]:
    """Transcribe the full patched chapter + per-issue windows.

    Returns (full_transcript_path_or_None, updated_issues, warnings).
    The warning list is populated when Whisper isn't available so the caller
    can mark issues `patched_unvalidated`.
    """
    layout.ensure()
    warnings: list[str] = []

    engine, _ = _import_whisper()
    if engine == "none":
        warnings.append(
            "Whisper not installed; patched audio not validated. "
            "Install faster-whisper or openai-whisper, then re-run with --validate-only."
        )
        for issue in issues:
            if issue.status == "patched":
                issue.status = "patched_unvalidated"
                issue.needs_human_listen = True
                issue.add_warning("Validation skipped — Whisper unavailable.")
        return None, issues, warnings

    # Full chapter transcript
    info(f"Transcribing full repaired chapter ({patched_audio.name}) with {model_name}...")
    try:
        full = transcribe(patched_audio, model_name=model_name)
    except Exception as e:
        warnings.append(f"Full-chapter transcription failed: {e}")
        full = None

    full_json_path = layout.transcripts_dir / f"{patched_audio.stem}_whisper.json"
    full_txt_path = layout.transcripts_dir / f"{patched_audio.stem}_whisper.txt"
    if full:
        write_json(full_json_path, full)
        full_txt_path.write_text(full["text"], encoding="utf-8")

    # Per-issue focused windows
    probe = probe_audio(patched_audio)
    sr = probe["sample_rate"] or 22050
    ch = probe["channels"] or 1

    # Build a lookup from issue_id → patched_start/end (from alignment, if any)
    patched_ranges: dict[str, tuple[float, float]] = {}
    if alignment and isinstance(alignment, dict):
        for ev in alignment.get("events", []):
            iid = ev.get("issue_id")
            ps = ev.get("patched_start")
            pe = ev.get("patched_end")
            if iid and ps is not None and pe is not None:
                patched_ranges[iid] = (float(ps), float(pe))

    for issue in issues:
        if issue.status not in {"patched", "patched_unvalidated"}:
            continue
        # Determine the window in patched-audio coordinates
        if issue.issue_id in patched_ranges:
            ps, pe = patched_ranges[issue.issue_id]
        else:
            # Fall back to the original estimated_timestamp
            ts = issue.estimated_timestamp
            if ts != ts:  # NaN
                issue.add_warning("validation: no patched timestamp available; skipping focused window")
                continue
            ps = ts
            pe = ts + max(1.0, issue.repair_duration_seconds or 1.0)

        win_start = max(0.0, ps - WINDOW_PRE)
        win_end = min(probe["duration"], pe + WINDOW_POST)
        win_path = layout.windows_dir / f"{issue.issue_id}_window.wav"
        try:
            _extract_window(patched_audio, win_start, win_end, win_path, sr, ch)
        except Exception as e:
            issue.add_warning(f"validation: window extract failed: {e}")
            continue

        try:
            win_transcript = transcribe(win_path, model_name=model_name)
        except Exception as e:
            issue.add_warning(f"validation: window transcription failed: {e}")
            continue

        win_json_path = layout.windows_dir / f"{issue.issue_id}_window_whisper.json"
        win_transcript["window"] = {
            "patched_start": ps, "patched_end": pe,
            "window_start": win_start, "window_end": win_end,
        }
        write_json(win_json_path, win_transcript)
        issue.status = "validated"

    return (full_json_path if full else None), issues, warnings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Whisper validation on a patched chapter.")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--patched-audio", type=Path, required=True)
    p.add_argument("--chapter-id", default=None)
    p.add_argument("--whisper-model", default=DEFAULT_MODEL)
    p.add_argument("--alignment", type=Path, default=None,
                   help="Sidecar alignment JSON next to the patched file.")
    args = p.parse_args(argv)

    plan = read_json(args.plan)
    chapter_id = args.chapter_id or plan.get("chapter_id") or "chapter"
    issues = [RepairIssue(**i) for i in plan.get("issues", [])]
    layout = OutputLayout(args.out_dir)
    layout.ensure()

    alignment = None
    align_path = args.alignment or args.patched_audio.with_suffix(".alignment.json")
    if align_path.exists():
        alignment = read_json(align_path)

    full, issues, warnings = validate_repairs(
        args.patched_audio, issues, layout, chapter_id,
        model_name=args.whisper_model, alignment=alignment,
    )

    plan["issues"] = [i.to_dict() for i in issues]
    plan["validation_step_completed_at"] = now_iso()
    if warnings:
        plan.setdefault("warnings", []).extend(warnings)
    write_json(args.plan, plan)
    if full:
        info(f"Full chapter transcript: {full}")
    for w in warnings:
        warn(w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
