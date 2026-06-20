"""Small shared helpers: pairing chunks, reading audio duration, logging."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}
TEXT_EXTS = {".txt", ".md"}


def get_logger(name: str = "audiobook_audit") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


@dataclass
class ChunkPair:
    chunk_id: str
    source_file: Path
    audio_file: Path


def discover_pairs_by_basename(source_dir: Path, audio_dir: Path) -> List[ChunkPair]:
    """Pair `<source_dir>/<id>.txt` with `<audio_dir>/<id>.<audio_ext>`."""
    pairs: List[ChunkPair] = []
    sources = {p.stem: p for p in source_dir.iterdir() if p.suffix.lower() in TEXT_EXTS}
    audios: Dict[str, Path] = {}
    for p in audio_dir.iterdir():
        if p.suffix.lower() in AUDIO_EXTS:
            # Keep first hit; warn (caller) if dupes — rare in practice.
            audios.setdefault(p.stem, p)

    for stem in sorted(sources.keys()):
        if stem in audios:
            pairs.append(ChunkPair(chunk_id=stem, source_file=sources[stem], audio_file=audios[stem]))
    return pairs


def discover_pairs_by_transcripts(
    source_dir: Path, transcripts_dir: Path, audio_dir: Optional[Path] = None
) -> List[ChunkPair]:
    """Decoupled-flow pairing: `<source_dir>/<id>.txt` with
    `<transcripts_dir>/<id>.whisper.json`. The audio need not exist on this
    machine — `audio_file` is set to the real file if `audio_dir` has it, else an
    expected (possibly absent) path, which transcripts-dir auditing tolerates."""
    sources = {p.stem: p for p in source_dir.iterdir() if p.suffix.lower() in TEXT_EXTS}
    audios: Dict[str, Path] = {}
    if audio_dir and audio_dir.is_dir():
        for p in audio_dir.iterdir():
            if p.suffix.lower() in AUDIO_EXTS:
                audios.setdefault(p.stem, p)

    pairs: List[ChunkPair] = []
    for stem in sorted(sources.keys()):
        if not (transcripts_dir / f"{stem}.whisper.json").exists():
            continue
        audio = audios.get(stem) or ((audio_dir or source_dir) / f"{stem}.mp3")
        pairs.append(ChunkPair(chunk_id=stem, source_file=sources[stem], audio_file=audio))
    return pairs


def load_manifest(manifest_path: Path) -> List[ChunkPair]:
    """Manifest format: {"chunks":[{"chunk_id":..,"source_file":..,"audio_file":..}, ...]}"""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    out: List[ChunkPair] = []
    for row in data.get("chunks", []):
        s = Path(row["source_file"])
        a = Path(row["audio_file"])
        if not s.is_absolute():
            s = (base / s).resolve()
        if not a.is_absolute():
            a = (base / a).resolve()
        out.append(ChunkPair(chunk_id=row["chunk_id"], source_file=s, audio_file=a))
    return out


def audio_duration_seconds(path: Path) -> float:
    """Best-effort duration probe. Falls back to 0.0 on failure (we still continue)."""
    try:
        from mutagen import File as MutagenFile  # type: ignore

        m = MutagenFile(str(path))
        if m is not None and m.info is not None and getattr(m.info, "length", None):
            return float(m.info.length)
    except Exception:
        pass
    return 0.0


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# Proper-noun heuristic used by detect.py to lower severity on name-only diffs.
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")


def tokenize_words(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def is_proper_noun_only_diff(source: str, transcript: str) -> bool:
    """True if the set-difference between source and transcript tokens is only
    Title-Cased / proper-noun-looking tokens. Conservative."""
    src_tokens = tokenize_words(source)
    tx_tokens = tokenize_words(transcript)
    if not src_tokens:
        return False
    src_lower = {t.lower() for t in src_tokens}
    tx_lower = {t.lower() for t in tx_tokens}
    only_in_src = src_lower - tx_lower
    only_in_tx = tx_lower - src_lower
    diff = only_in_src | only_in_tx
    if not diff:
        return False
    # Look at the original-cased forms
    cased_diff: List[str] = []
    for t in src_tokens + tx_tokens:
        if t.lower() in diff:
            cased_diff.append(t)
    if not cased_diff:
        return False
    return all(tok[:1].isupper() for tok in cased_diff)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def chunk_iter(it: Iterable, n: int):
    buf: list = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def derive_chunk_id_from_audio(audio_path: Path) -> str:
    return audio_path.stem


def find_source_for_audio(audio_path: Path, source_dir: Path) -> Optional[Path]:
    for ext in TEXT_EXTS:
        candidate = source_dir / f"{audio_path.stem}{ext}"
        if candidate.exists():
            return candidate
    return None
