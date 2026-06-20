"""Post-audit chapter assembly.

After the audit has processed every chunk, group the chunks by chapter and write
each chapter (ALL audited chapters, regardless of flags) into a separate
completed-output folder as a single stitched ``<chapter>.mp3`` (ffmpeg concat in
chunk-id order). If ffmpeg is unavailable or a stitch fails, fall back to copying
the chapter's chunk files into ``<completed>/<chapter>/`` so nothing is lost.

Leaf module (stdlib only, duck-typed input) so it imports without faster-whisper
and is unit-testable without real audio.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, List, Tuple

__all__ = ["chapter_of", "best_chunk_audio", "assemble_completed_chapters"]


def chapter_of(chunk_id: str) -> str:
    """Chapter key for a chunk id: strip the trailing ``_<seq>``.

    ``ch07_0002`` -> ``ch07``; ``ch07_5_0001`` -> ``ch07_5`` (interludes/Part
    dividers keep their ``_5`` / ``_6`` suffix); ``ch00_0010`` -> ``ch00``.
    """
    return re.sub(r"_\d+$", "", chunk_id)


def best_chunk_audio(chunk_id: str, base_audio: Path) -> Path:
    """Pick the highest-versioned repaired audio for a chunk, else the base.

    Accepted repairs are promoted beside the original in ``_gen/<ch>/`` as
    ``<cid>_repaired_v<NNN>.mp3`` (and a legacy unversioned ``<cid>_repaired.mp3``).
    Returns the highest-version repaired file when any exist, otherwise
    ``base_audio`` unchanged — so a chapter with no repairs stitches its originals.

    Only files in the same directory as ``base_audio`` are considered, and the
    base ``<cid>.mp3`` itself is never matched (the ``_repaired`` infix guards it).
    """
    d = base_audio.parent
    best, best_v = base_audio, -1
    for cand in d.glob(f"{chunk_id}_repaired*.mp3"):
        m = re.search(r"_repaired_v(\d+)\.mp3$", cand.name)
        v = int(m.group(1)) if m else 0  # unversioned <cid>_repaired.mp3 -> v0
        if v > best_v:
            best, best_v = cand, v
    return best


def _ffmpeg_concat(audio_files: List[Path], out_mp3: Path) -> bool:
    """Concat (re-encode to real MP3) the files into out_mp3. False on any failure.

    Re-encodes with libmp3lame rather than ``-c copy`` because Speechify's
    ``/v1/audio/speech`` returns WAV written under a ``.mp3`` name; ``-c copy``
    would reject that. Returns False (caller falls back to copy) if ffmpeg is
    not on PATH.
    """
    if not shutil.which("ffmpeg"):
        return False
    listing = out_mp3.parent / f"_concat_{out_mp3.stem}.txt"
    listing.write_text("".join(f"file '{Path(p).as_posix()}'\n" for p in audio_files), encoding="utf-8")
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-c:a", "libmp3lame", "-q:a", "2", str(out_mp3)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        ok = res.returncode == 0
    except Exception:  # noqa: BLE001 — any ffmpeg failure falls back to copy
        ok = False
    finally:
        try:
            listing.unlink()
        except OSError:
            pass
    return ok


def assemble_completed_chapters(
    chunk_audio_pairs: Iterable[Tuple[str, str]],
    completed_dir: Path,
    *,
    log=print,
) -> List[str]:
    """Assemble each chapter's audited chunk audio into ``completed_dir``.

    ``chunk_audio_pairs``: iterable of ``(chunk_id, audio_file_path)`` — typically
    ``[(c.chunk_id, c.audio_file) for c in report.chunks]``. Groups by
    :func:`chapter_of`, stitches each chapter's existing chunk audio (chunk-id
    order) into ``<completed_dir>/<chapter>.mp3``, and falls back to copying the
    chunk files into ``<completed_dir>/<chapter>/`` when ffmpeg is unavailable or
    the stitch fails. Returns the list of chapters written. Read-only on the
    source audio; writes only under ``completed_dir``.
    """
    completed_dir = Path(completed_dir)
    completed_dir.mkdir(parents=True, exist_ok=True)

    by_ch: dict[str, List[Tuple[str, str]]] = {}
    for cid, af in chunk_audio_pairs:
        # IGNORE non-chunk / aggregate inputs. A real chunk id ends in a sequence
        # number (``ch00_0017``); a stitched full chapter (``ch00_stitched``) or a
        # repaired/assembled output does not. Concatenating one of those as if it were
        # a chunk would double or garble the chapter (e.g. summing the 39 chunks AND
        # the already-stitched chapter -> ~2x duration).
        if not re.search(r"_\d+$", cid):
            continue
        name = Path(af).name.lower() if af else ""
        if any(tag in name for tag in ("stitched", "repaired", "_concat", "completed")):
            continue
        by_ch.setdefault(chapter_of(cid), []).append((cid, af))

    written: List[str] = []
    for ch in sorted(by_ch):
        items = sorted(by_ch[ch], key=lambda t: t[0])
        # Per chunk, upgrade the base audio to its highest promoted repair
        # (<cid>_repaired_v<NNN>.mp3 beside it in _gen/<ch>/), defaulting to the
        # base <cid>.mp3 when that chunk has no repairs.
        files: List[Path] = []
        for cid, af in items:
            if not af:
                continue
            base = Path(af)
            if not base.exists():
                continue
            files.append(best_chunk_audio(cid, base))
        if not files:
            log(f"  [completed] {ch}: no chunk audio available — skipped")
            continue
        out_mp3 = completed_dir / f"{ch}.mp3"
        if _ffmpeg_concat(files, out_mp3):
            log(f"  [completed] stitched {ch} ({len(files)} chunks) -> {out_mp3.name}")
            written.append(ch)
            continue
        # Fallback: copy the chunk files (ffmpeg unavailable or stitch failed).
        dest = completed_dir / ch
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)
        log(f"  [completed] copied {len(files)} chunk(s) for {ch} -> {ch}/ (ffmpeg unavailable)")
        written.append(ch)
    return written
