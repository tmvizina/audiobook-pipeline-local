#!/usr/bin/env python3
"""
normalize_repair_audio.py

Take each newly-generated (or manually-supplied) repair audio clip and produce
a normalized WAV suitable for splicing into the chapter audio.

Operations applied:
    - Convert to WAV PCM (16-bit)
    - Resample to the chapter's sample rate
    - Force the chapter's channel count (mono ↔ stereo conversion via channel mix)
    - Trim runaway leading/trailing silence (preserves a small breath)
    - Loudness-match to the chapter's mean dBFS (within reason)
    - Reject obviously-broken clips: silent, clipped, or wildly wrong duration

The point of normalization is so that when patch_audio.py concatenates the
clip into the chapter, the seams don't pop, the loudness doesn't jump, and
the timestamps stay consistent.

We use plain ffmpeg for everything — no soundfile/librosa requirement.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from _common import (
    RepairIssue, OutputLayout,
    have_ffmpeg, probe_audio, measure_loudness_dbfs,
    read_json, write_json,
    info, warn, err, now_iso,
)


# Defaults match common Speechify output. The chapter probe overrides these.
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_CHANNELS = 1

# Reject thresholds
SILENT_DBFS_THRESHOLD = -50.0     # mean dBFS below this → call it silence
CLIP_PCT_THRESHOLD = 1.0          # >1% of samples at full scale → clipped
DURATION_LOWER_RATIO = 0.25       # repair < 25% of expected → too short
DURATION_UPPER_RATIO = 4.00       # repair > 400% of expected → way too long
# Expected duration estimate: ~16 characters per second for spoken English
CHARS_PER_SECOND_ESTIMATE = 16.0

# Silence-trim parameters (silenceremove filter)
SILENCE_TRIM_DB = "-40dB"
SILENCE_TRIM_DUR = "0.25"  # only trim silence runs ≥250 ms; keep small breaths


def estimate_expected_duration(text: str) -> float:
    if not text:
        return 0.0
    return max(0.5, len(text) / CHARS_PER_SECOND_ESTIMATE)


def normalize_one(
    src: Path,
    dst: Path,
    *,
    target_sample_rate: int,
    target_channels: int,
    target_loudness_dbfs: float | None = None,
) -> dict:
    """Normalize a single repair clip into dst (WAV).

    Returns a small dict of metadata: out_duration, mean_dbfs, peak_dbfs,
    sample_rate, channels, warnings (list).
    """
    if not have_ffmpeg():
        raise RuntimeError("ffmpeg/ffprobe required for normalization")
    if not src.exists():
        raise FileNotFoundError(f"Source audio missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.wav")

    # Build filter chain:
    #   silenceremove (LEADING silence only) → optional volume adjust → resample/channels
    # IMPORTANT: only the leading silence is trimmed. The previous formulation added
    # `stop_periods=1:...`, which does NOT mean "trim the trailing silence" — it makes
    # ffmpeg cut the clip at the FIRST internal silence run (every sentence gap),
    # collapsing a 13s multi-sentence paragraph to its first ~1s phrase. That silently
    # truncated every multi-pause repair clip (then evaluate_clip rejected it as
    # "much shorter than expected"). Leading-only trim cannot truncate internal/trailing
    # content and cannot destroy short clips (unlike the older areverse approach); a
    # little trailing silence is harmless across the crossfade splice.
    filters: list[str] = []
    filters.append(
        f"silenceremove="
        f"start_periods=1:start_silence={SILENCE_TRIM_DUR}:start_threshold={SILENCE_TRIM_DB}:"
        f"detection=peak"
    )

    if target_loudness_dbfs is not None:
        # We don't know the source dBFS yet at filter-graph build time, so
        # measure it via volumedetect and patch the volume= in a second pass.
        pass

    af = ",".join(filters)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-af", af,
        "-ar", str(target_sample_rate),
        "-ac", str(target_channels),
        "-c:a", "pcm_s16le",
        str(tmp),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode != 0:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg normalize step 1 failed: {result.stderr.strip()[:300]}"
        )

    # Optional loudness match
    if target_loudness_dbfs is not None:
        cur_mean, cur_peak = measure_loudness_dbfs(tmp)
        if cur_mean != -float("inf") and cur_mean != cur_mean:  # NaN guard
            cur_mean = -float("inf")
        if cur_mean != -float("inf"):
            gain_db = target_loudness_dbfs - cur_mean
            # Clamp gain so we don't blow out a clean clip
            gain_db = max(-12.0, min(12.0, gain_db))
            if abs(gain_db) > 0.5:
                tmp2 = tmp.with_suffix(".gain.wav")
                gcmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(tmp),
                    "-af", f"volume={gain_db:+.2f}dB",
                    "-ar", str(target_sample_rate),
                    "-ac", str(target_channels),
                    "-c:a", "pcm_s16le",
                    str(tmp2),
                ]
                gres = subprocess.run(gcmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                if gres.returncode == 0:
                    tmp.unlink(missing_ok=True)
                    tmp2.replace(tmp)
                else:
                    warn(f"Loudness pass failed; keeping un-leveled clip: "
                         f"{gres.stderr.strip()[:200]}")

    tmp.replace(dst)
    probe = probe_audio(dst)
    mean_db, peak_db = measure_loudness_dbfs(dst)
    return {
        "out_path": str(dst),
        "duration": probe["duration"],
        "sample_rate": probe["sample_rate"],
        "channels": probe["channels"],
        "mean_dbfs": mean_db if mean_db != -float("inf") else None,
        "peak_dbfs": peak_db if peak_db != -float("inf") else None,
    }


def evaluate_clip(metrics: dict, expected_duration: float) -> tuple[bool, list[str]]:
    """Return (is_acceptable, warnings).

    Conservative re-acceptance for short clips:
      - `mean is None` means ffmpeg's volumedetect didn't get a stable RMS,
        which is common for very short clips. We trust the peak instead.
      - Duration-ratio rejection has an absolute floor of 0.10s — any clip
        ≥0.10s with healthy peak is presumed real even if it's far below the
        per-character estimate (which over-predicts short utterances).
    """
    warnings: list[str] = []
    mean = metrics.get("mean_dbfs")
    peak = metrics.get("peak_dbfs")
    dur = metrics.get("duration", 0.0)

    peak_alive = peak is not None and peak > SILENT_DBFS_THRESHOLD

    if (mean is None or mean <= SILENT_DBFS_THRESHOLD) and not peak_alive:
        warnings.append(
            f"clip silent: mean={mean} dBFS, peak={peak} dBFS — rejected"
        )
        return False, warnings
    if mean is None and peak_alive:
        warnings.append(
            f"clip mean loudness unmeasurable (short clip) but peak={peak} dBFS "
            f"is healthy — accepting"
        )
    if peak is not None and peak >= -0.05:
        warnings.append(f"clip peak {peak} dBFS at or above 0 dBFS — likely clipped")

    # Hard floor: anything below 0.10s really is suspicious.
    MIN_ABSOLUTE_DURATION = 0.10
    if dur < MIN_ABSOLUTE_DURATION:
        warnings.append(
            f"clip {dur:.2f}s below absolute minimum {MIN_ABSOLUTE_DURATION:.2f}s — rejected"
        )
        return False, warnings

    if expected_duration > 0:
        # Only enforce the ratio when expected is long enough for the
        # CHARS_PER_SECOND estimate to be meaningful. For short utterances
        # ("1.", "Tomas.") the estimate over-predicts. Skip the lower-ratio
        # check when expected_duration < 1s and the clip is at least 0.10s.
        if expected_duration >= 1.0 and dur < expected_duration * DURATION_LOWER_RATIO:
            warnings.append(
                f"clip {dur:.2f}s is much shorter than expected "
                f"~{expected_duration:.2f}s — rejected"
            )
            return False, warnings
        if dur > expected_duration * DURATION_UPPER_RATIO:
            warnings.append(
                f"clip {dur:.2f}s is much longer than expected "
                f"~{expected_duration:.2f}s — rejected"
            )
            return False, warnings
    return True, warnings


# ---------------------------------------------------------------------------
# Orchestration over a list of issues
# ---------------------------------------------------------------------------

_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".aac", ".m4a", ".flac"}


def _resolve_raw_audio(issue: RepairIssue, layout: OutputLayout) -> Path | None:
    """Locate the generated repair clip for this issue.

    Prefer the explicit ``raw_audio_path`` set during the SAME-process generate
    step. But in ``--patch-only`` mode the issues are re-parsed from the QA report
    and carry no ``raw_audio_path``, so fall back to the conventional location
    ``generate_speechify_repairs`` writes:
    ``<out>/audio_raw/<chapter>/<issue_id>.mp3`` (tolerating other audio
    extensions a future ``audio_format`` might produce).
    """
    if issue.raw_audio_path and Path(issue.raw_audio_path).exists():
        return Path(issue.raw_audio_path)
    chap_dir = layout.audio_raw_dir / (issue.chapter_id or "")
    cand = chap_dir / f"{issue.issue_id}.mp3"
    if cand.exists():
        return cand
    if chap_dir.exists():
        for p in sorted(chap_dir.glob(f"{issue.issue_id}.*")):
            if p.suffix.lower() in _AUDIO_EXTS:
                return p
    return Path(issue.raw_audio_path) if issue.raw_audio_path else None


def normalize_for_issues(
    issues: list[RepairIssue],
    layout: OutputLayout,
    chapter_audio: Path,
    manual_audio_dir: Path | None = None,
) -> list[RepairIssue]:
    """Normalize each issue's repair audio into audio_normalized/<chapter>/."""
    target_sr = DEFAULT_SAMPLE_RATE
    target_ch = DEFAULT_CHANNELS
    target_loudness: float | None = None
    if chapter_audio.exists():
        try:
            probe = probe_audio(chapter_audio)
            target_sr = probe["sample_rate"] or DEFAULT_SAMPLE_RATE
            target_ch = probe["channels"] or DEFAULT_CHANNELS
            mean, _ = measure_loudness_dbfs(chapter_audio)
            if mean != -float("inf"):
                target_loudness = mean
        except Exception as e:
            warn(f"Could not probe chapter audio for normalization targets: {e}")

    if not issues:
        return issues
    chapter = issues[0].chapter_id
    out_dir = layout.audio_norm_dir / chapter
    out_dir.mkdir(parents=True, exist_ok=True)

    for issue in issues:
        # Determine the source audio for this issue
        if issue.decision == "manual":
            if manual_audio_dir:
                src = (manual_audio_dir / Path(issue.repair_audio_path).name
                       if issue.repair_audio_path else None)
            else:
                src = Path(issue.repair_audio_path) if issue.repair_audio_path else None
        else:
            src = _resolve_raw_audio(issue, layout)

        if not src or not src.exists():
            if issue.status in {"planned", "generated"}:
                issue.add_warning(f"normalize: source audio not found at {src}")
                issue.status = "error"
                issue.error = f"normalize: missing source audio {src}"
            continue

        dst = out_dir / f"{issue.issue_id}_normalized.wav"
        try:
            metrics = normalize_one(
                src, dst,
                target_sample_rate=target_sr,
                target_channels=target_ch,
                target_loudness_dbfs=target_loudness,
            )
        except Exception as e:
            issue.add_warning(f"normalize failed: {e}")
            issue.status = "error"
            issue.error = f"normalize: {e}"
            continue

        expected_dur = estimate_expected_duration(issue.repair_text or issue.expected_text)
        ok_clip, warnings = evaluate_clip(metrics, expected_dur)
        for w in warnings:
            issue.add_warning(w)
        if not ok_clip:
            issue.status = "generation_rejected"
            dst.unlink(missing_ok=True)
            err(f"  {issue.issue_id}: clip rejected — {'; '.join(warnings)}")
            continue

        issue.normalized_audio_path = str(dst)
        issue.repair_duration_seconds = metrics["duration"]
        issue.status = "normalized"

    return issues


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Normalize repair audio clips for patching.")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--chapter-audio", type=Path, required=True)
    p.add_argument("--manual-audio-dir", type=Path, default=None,
                   help="Directory containing user-supplied repair clips for 'manual' decisions.")
    args = p.parse_args(argv)

    plan = read_json(args.plan)
    issues = [RepairIssue(**i) for i in plan.get("issues", [])]
    layout = OutputLayout(args.out_dir)
    layout.ensure()

    issues = normalize_for_issues(
        issues, layout, args.chapter_audio,
        manual_audio_dir=args.manual_audio_dir,
    )

    plan["issues"] = [i.to_dict() for i in issues]
    plan["normalize_step_completed_at"] = now_iso()
    write_json(args.plan, plan)
    info(f"Normalized {sum(1 for i in issues if i.status == 'normalized')} / {len(issues)} clip(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
