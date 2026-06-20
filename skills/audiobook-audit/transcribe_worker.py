#!/usr/bin/env python3
"""Standalone Whisper transcription worker for the decoupled two-machine flow.

One machine's half of the work. Reads a shard file (produced by the
audiobook-batch-pipeline `split_shards.py`), transcribes each chunk's audio with
large-v3, and writes `<out>/<chunk_id>.whisper.json` — the *exact* schema the
audit consumes via `--transcripts-dir`. Both machines commit their transcripts to
git; the audit then runs from the collected set.

Backends (auto-selected, override with --backend):
  * faster-whisper on CUDA (float16) — for the GPU box (e.g. a 3080 Ti). Fast.
  * mlx-whisper — Apple-silicon native; the practical way to run large-v3 on a
    Mac (plain faster-whisper there is CPU-only and very slow).
  * faster-whisper on CPU — portable fallback.

Shard file format (either shape works):
    {"machine": "pc", "model": "large-v3", "chunks": [
        {"chunk_id": "ch07_0001", "audio_path": "audio/chunks/ch07_0001.mp3"}, ...]}
  or just a JSON list of those chunk objects.

Resume-safe: a chunk whose `<out>/<id>.whisper.json` already exists is skipped
unless --overwrite.

Usage:
    python transcribe_worker.py --shard shard_pc.json --audio-root /path/to/prep \
        --out /path/to/prep/transcripts
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from audiobook_audit.models import Transcript, TranscriptSegment, WordTimestamp  # noqa: E402
from audiobook_audit.utils import audio_duration_seconds, get_logger, write_json  # noqa: E402

logger = get_logger("transcribe_worker")

DEFAULT_MODEL = "large-v3"
# Apple-silicon native large-v3 weights. Override with --mlx-repo.
DEFAULT_MLX_REPO = "mlx-community/whisper-large-v3-mlx"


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


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------

def _cuda_available() -> bool:
    try:
        import ctranslate2  # type: ignore

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _mlx_available() -> bool:
    if platform.system() != "Darwin":
        return False
    try:
        import mlx_whisper  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def choose_backend(requested: str) -> Tuple[str, str, str]:
    """Return (backend, device, compute_type).

    backend: "faster" | "mlx".  Auto prefers CUDA, then MLX (mac), then CPU.
    """
    if requested == "mlx":
        return "mlx", "mps", "mlx"
    if requested == "faster-cuda":
        return "faster", "cuda", "float16"
    if requested == "faster-cpu":
        return "faster", "cpu", "int8"
    # auto
    if _cuda_available():
        return "faster", "cuda", "float16"
    if _mlx_available():
        return "mlx", "mps", "mlx"
    return "faster", "cpu", "int8"


# ---------------------------------------------------------------------------
# MLX adapter → audit Transcript schema
# ---------------------------------------------------------------------------

def _transcribe_mlx(audio_path: Path, chunk_id: str, model_repo: str, language: str) -> Transcript:
    import mlx_whisper  # type: ignore

    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model_repo,
        language=language,
        word_timestamps=True,
    )
    segs: List[TranscriptSegment] = []
    for i, s in enumerate(result.get("segments", [])):
        words: List[WordTimestamp] = []
        for w in s.get("words", []) or []:
            ws, we = w.get("start"), w.get("end")
            if ws is None or we is None:
                continue
            words.append(WordTimestamp(
                word=str(w.get("word", "")).strip(),
                start=float(ws), end=float(we),
                probability=w.get("probability"),
            ))
        segs.append(TranscriptSegment(
            index=i, start=float(s.get("start", 0.0) or 0.0),
            end=float(s.get("end", 0.0) or 0.0),
            text=str(s.get("text", "")).strip(), words=words,
            avg_logprob=s.get("avg_logprob"), no_speech_prob=s.get("no_speech_prob"),
        ))
    duration = (segs[-1].end if segs else 0.0) or audio_duration_seconds(audio_path)
    return Transcript(
        chunk_id=chunk_id, language=result.get("language", language), duration=duration,
        text=str(result.get("text", "")).strip(), segments=segs,
        model=model_repo, compute_type="mlx", beam_size=0, temperature=0.0,
    )


# ---------------------------------------------------------------------------
# Shard loading
# ---------------------------------------------------------------------------

def _load_shard(shard_path: Path, audio_root: Optional[Path]) -> List[Tuple[str, Path]]:
    data = json.loads(shard_path.read_text(encoding="utf-8"))
    rows = data["chunks"] if isinstance(data, dict) else data
    out: List[Tuple[str, Path]] = []
    base = audio_root or shard_path.parent
    for row in rows:
        cid = row["chunk_id"]
        ap = Path(row["audio_path"])
        if not ap.is_absolute():
            ap = (base / ap)
        out.append((cid, ap))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Whisper transcription worker (one machine's shard).")
    p.add_argument("--shard", type=Path, required=True, help="Shard JSON from split_shards.py.")
    p.add_argument("--out", type=Path, required=True, help="Where to write <chunk_id>.whisper.json.")
    p.add_argument("--audio-root", type=Path, default=None,
                   help="Root for relative audio_path entries (default: shard's directory).")
    p.add_argument("--model", default=DEFAULT_MODEL, help="faster-whisper model size (default large-v3).")
    p.add_argument("--backend", default="auto",
                   choices=["auto", "mlx", "faster-cuda", "faster-cpu"],
                   help="Transcription backend (default auto: CUDA > MLX > CPU).")
    p.add_argument("--mlx-repo", default=DEFAULT_MLX_REPO, help="HF repo for the MLX model.")
    p.add_argument("--language", default="en")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--overwrite", action="store_true", help="Re-transcribe even if output exists.")
    args = p.parse_args(argv)

    backend, device, compute_type = choose_backend(args.backend)
    logger.info("Backend=%s device=%s compute=%s model=%s",
                backend, device, compute_type, args.mlx_repo if backend == "mlx" else args.model)

    chunks = _load_shard(args.shard, args.audio_root)
    if not chunks:
        logger.error("Shard %s has no chunks.", args.shard)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)

    # faster-whisper: load the model once and reuse (WhisperRunner is lazy).
    runner = None
    if backend == "faster":
        from audiobook_audit.transcribe import WhisperConfig, WhisperRunner

        runner = WhisperRunner(WhisperConfig(
            model_size=args.model, device=device, compute_type=compute_type,
            language=args.language, beam_size=args.beam_size,
            vad_filter=False, word_timestamps=True,
        ))

    done = skipped = failed = 0
    t0 = time.monotonic()
    for idx, (cid, audio_path) in enumerate(chunks, 1):
        out_json = args.out / f"{cid}.whisper.json"
        if out_json.exists() and not args.overwrite:
            skipped += 1
            continue
        if not audio_path.exists():
            logger.error("[%d/%d] %s: audio missing at %s", idx, len(chunks), cid, audio_path)
            failed += 1
            continue
        try:
            if backend == "mlx":
                tx = _transcribe_mlx(audio_path, cid, args.mlx_repo, args.language)
            else:
                assert runner is not None
                tx = runner.transcribe(audio_path, cid, second_pass=False)
            if tx.duration <= 0:
                tx.duration = audio_duration_seconds(audio_path)
            write_json(out_json, tx.model_dump())
            (args.out / f"{cid}.transcript.txt").write_text(tx.text, encoding="utf-8")
            done += 1
            logger.info("[%d/%d] %s ok (%.1fs audio, %d segs)",
                        idx, len(chunks), cid, tx.duration, len(tx.segments))
        except Exception as e:  # noqa: BLE001
            logger.error("[%d/%d] %s FAILED: %s", idx, len(chunks), cid, e)
            failed += 1

    dt = time.monotonic() - t0
    logger.info("Shard done in %.1fs: %d transcribed, %d skipped, %d failed → %s",
                dt, done, skipped, failed, args.out)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
