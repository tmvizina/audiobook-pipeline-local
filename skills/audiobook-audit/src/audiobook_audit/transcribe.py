"""Whisper transcription (Pass 1) using faster-whisper.

The model is loaded once and reused across chunks. We expose enough config to
make the run deterministic-ish: beam search, temperature 0 (with optional
fallback list), word timestamps, configurable VAD.

A second pass with different settings can be requested by the caller and is
used by detect.py for consensus.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .models import Transcript, TranscriptSegment, WordTimestamp
from .utils import get_logger

logger = get_logger(__name__)


def _enable_cuda_dlls() -> None:
    """Put the pip-installed NVIDIA CUDA libs on the Windows DLL search path.

    faster-whisper/ctranslate2 load cublas/cudnn/cudart by name; on Windows the
    nvidia-*-cu12 wheels drop those DLLs under site-packages/nvidia/*/bin, which
    is NOT on PATH by default — so without this the model silently falls back to
    CPU (very slow). No-op off Windows or when the wheels aren't installed.
    """
    import os
    import sys
    if sys.platform != "win32":
        return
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


@dataclass
class WhisperConfig:
    model_size: str = "large-v3"
    device: str = "auto"  # "cpu" | "cuda" | "auto"
    compute_type: str = "auto"  # e.g. "int8", "float16", "auto"
    language: Optional[str] = "en"
    beam_size: int = 5
    temperature: float = 0.0
    # VAD defaults OFF for the comparison pass. TTS narration is clean and
    # continuous, so VAD buys little — and it is the main culprit for clipping
    # short unstressed words ("of"/"to"/"a"), which then read as missing/mangled
    # and get falsely re-added. Re-enable per-run if a source has real silence.
    vad_filter: bool = False
    word_timestamps: bool = True
    # Pass-2 (consensus) overrides — kept separate so the primary stays stable.
    second_pass_temperature: float = 0.2
    second_pass_beam_size: int = 1


class WhisperRunner:
    """Lazy-loaded wrapper around `faster_whisper.WhisperModel`."""

    def __init__(self, cfg: WhisperConfig):
        self.cfg = cfg
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as e:  # pragma: no cover - import guard
            raise RuntimeError(
                "faster-whisper is required. Install via `pip install -r requirements.txt`."
            ) from e
        logger.info(
            "Loading Whisper model=%s device=%s compute_type=%s",
            self.cfg.model_size, self.cfg.device, self.cfg.compute_type,
        )
        self._model = WhisperModel(
            self.cfg.model_size,
            device=self.cfg.device,
            compute_type=self.cfg.compute_type,
        )

    def transcribe(
        self,
        audio_path: Path,
        chunk_id: str,
        *,
        second_pass: bool = False,
    ) -> Transcript:
        self._ensure_model()
        assert self._model is not None

        beam = self.cfg.second_pass_beam_size if second_pass else self.cfg.beam_size
        temp = self.cfg.second_pass_temperature if second_pass else self.cfg.temperature

        # `vad_filter` reduces hallucination during silence — a real risk for TTS.
        segments_iter, info = self._model.transcribe(
            str(audio_path),
            language=self.cfg.language,
            beam_size=beam,
            temperature=temp,
            vad_filter=self.cfg.vad_filter,
            word_timestamps=self.cfg.word_timestamps,
            # condition_on_previous_text=False lowers hallucination across long files;
            # since we transcribe per-chunk this is the safe default.
            condition_on_previous_text=False,
        )

        segs: List[TranscriptSegment] = []
        full_parts: List[str] = []
        for i, s in enumerate(segments_iter):
            words: List[WordTimestamp] = []
            if getattr(s, "words", None):
                for w in s.words:
                    if w.start is None or w.end is None:
                        continue
                    words.append(
                        WordTimestamp(
                            word=w.word.strip(),
                            start=float(w.start),
                            end=float(w.end),
                            probability=getattr(w, "probability", None),
                        )
                    )
            seg = TranscriptSegment(
                index=i,
                start=float(s.start or 0.0),
                end=float(s.end or 0.0),
                text=(s.text or "").strip(),
                words=words,
                avg_logprob=getattr(s, "avg_logprob", None),
                no_speech_prob=getattr(s, "no_speech_prob", None),
            )
            segs.append(seg)
            full_parts.append(seg.text)

        return Transcript(
            chunk_id=chunk_id,
            language=getattr(info, "language", self.cfg.language),
            duration=float(getattr(info, "duration", 0.0) or 0.0),
            text=" ".join(full_parts).strip(),
            segments=segs,
            model=self.cfg.model_size,
            compute_type=self.cfg.compute_type,
            beam_size=beam,
            temperature=temp,
        )
