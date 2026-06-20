"""Command-line entry point + orchestration of the three passes."""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from .align import align_sentences
from .detect import detect_issues
from .models import (
    AudiobookReport,
    ChunkReport,
    ReportSettings,
    Transcript,
)
from .normalize import (
    build_source_units,
    compile_reverse_pronunciation,
    load_pronunciation_reverse,
    normalize_for_compare,
)
from .speechmarks import (
    annotate_issues,
    load_speechmarks,
    speechmark_path_for_audio,
)
from .assemble import assemble_completed_chapters
from .spanscore import span_similarity
from .localized import detect_localized_garbles
from .failure_memory import FailureMemory, default_memory_dir
from .tier2 import Tier2Config, run_tier2_phase, drift_sample
from .report import (
    update_summary,
    write_chunk_report,
    write_combined,
    write_markdown_summary,
)
from .transcribe import WhisperConfig, WhisperRunner
from .utils import (
    ChunkPair,
    audio_duration_seconds,
    discover_pairs_by_basename,
    discover_pairs_by_transcripts,
    get_logger,
    load_manifest,
    safe_read_text,
    write_json,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audit_audiobook",
        description="Three-pass QA for TTS audiobook chunks.",
    )
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path, help="Path to manifest JSON.")
    inputs.add_argument(
        "--source-dir",
        type=Path,
        help="Directory of source text chunks (used with --audio-dir).",
    )

    p.add_argument("--audio-dir", type=Path, help="Directory of audio chunks.")
    p.add_argument("--out", type=Path, required=True, help="Output reports directory.")

    p.add_argument("--model", default="large-v3", help="Whisper model size (default large-v3 for max accuracy).")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--compute-type", default="auto", help="e.g. int8, float16, auto")
    p.add_argument("--language", default="en", help="Force language code (e.g. en).")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.0)
    # VAD is OFF by default for the comparison pass — see WhisperConfig. It clips
    # short function words on clean TTS audio, which then read as missing/mangled.
    p.add_argument("--vad", action="store_true", help="Enable Whisper VAD filter (off by default).")
    p.add_argument("--no-vad", action="store_true",
                   help="(deprecated, now a no-op — VAD is off by default).")
    p.add_argument("--no-word-timestamps", action="store_true")

    p.add_argument(
        "--second-whisper-pass",
        action="store_true",
        help="Run a second Whisper pass with different settings for consensus.",
    )

    p.add_argument(
        "--transcripts-dir",
        type=Path,
        default=None,
        help=(
            "Use precomputed <chunk_id>.whisper.json from this directory instead "
            "of transcribing inline (the decoupled two-machine flow: a worker on "
            "each machine writes these, then the audit consumes them). The Whisper "
            "model is never loaded when every chunk already has a transcript here, "
            "so the audio files need not be present on the auditing machine."
        ),
    )

    p.add_argument(
        "--pronunciation-guide",
        type=Path,
        default=None,
        help=(
            "Markdown guide with an | Original | Replacement | table. At COMPARE "
            "time the source's pronunciation respellings (e.g. 'DAH-si') are "
            "reversed to the natural spelling ('Dossi') before similarity scoring, "
            "so respelled names don't read as false-positive defects. The reported "
            "source text and any repair keep the respelling. Auto-discovered near "
            "the source dir if not given; pass --no-pronunciation-guide to disable."
        ),
    )
    p.add_argument("--no-pronunciation-guide", action="store_true",
                   help="Disable compare-time pronunciation reversal.")

    p.add_argument(
        "--speechmarks-dir",
        type=Path,
        default=None,
        help=(
            "Directory of Speechify <chunk_id>.speechmarks.json files. Default: "
            "look next to each audio file. When a chunk has speechmarks (S6), its "
            "flags get exact ms localization (timestamp_confidence=speechmark_exact, "
            "anchor_source=speechmark) and an engine-input presence cross-tab; "
            "chunks without fall back to Whisper-neighbor estimation."
        ),
    )
    p.add_argument("--no-speechmarks", action="store_true",
                   help="Disable S6 speechmark localization/presence (Whisper-only).")

    p.add_argument(
        "--completed-dir",
        type=Path,
        default=None,
        help=(
            "If set, after every chunk is audited, assemble each chapter (ALL "
            "audited chapters, regardless of flags) into a stitched <chapter>.mp3 "
            "in this folder (ffmpeg concat in chunk-id order; falls back to copying "
            "the chunk files into <completed>/<chapter>/ if ffmpeg is unavailable)."
        ),
    )

    p.add_argument("--sentence-threshold", type=float, default=0.78)
    p.add_argument("--paragraph-threshold", type=float, default=0.82)
    p.add_argument("--mangled-low", type=float, default=0.45)
    p.add_argument("--mangled-high", type=float, default=0.78)
    p.add_argument("--repair-confidence", type=float, default=0.75)
    p.add_argument("--min-missing-phrase-chars", type=int, default=12)

    # --- Tier-2 failure-memory agent (OFF by default; tier-1 is unchanged unless set) ---
    p.add_argument("--tier2", action="store_true",
                   help="Enable the tier-2 failure-memory investigative agent (off by default). "
                        "Runs only on borderline/low-confidence segments + a small drift sample; "
                        "adds grounded flags, never lowers a tier-1 flag, never decides regeneration.")
    p.add_argument("--failure-memory-dir", type=Path, default=None,
                   help="Failure-memory directory (one <type_id>.json per type). "
                        "Default: auto-discover docs/qa-agent/failure-memory near the source.")
    p.add_argument("--tier2-backend", default="auto", choices=["auto", "claude-cli", "anthropic", "off"])
    p.add_argument("--tier2-model", default="sonnet", help="opus | sonnet | haiku | full id")
    p.add_argument("--tier2-concurrency", type=int, default=3,
                   help="Max simultaneous claude-cli investigations (default 3). The clamp that "
                        "keeps memory bounded — each claude-cli call is a full Claude Code process.")
    p.add_argument("--tier2-acoustic", action="store_true",
                   help="Enable the tier-2-ONLY on-demand acoustic probe (f0/HNR/spectral-flatness) "
                        "on one suspect span. Needs librosa; degrades to no-op if unavailable.")

    p.add_argument("--limit", type=int, default=0, help="Process only the first N chunks (0 = all).")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _discover_pronunciation_guide(args: argparse.Namespace, max_hops: int = 9) -> Optional[Path]:
    """Walk up from the source/manifest dir looking for a pronunciation guide.

    A fallback only — the batch pipeline passes --pronunciation-guide explicitly.
    """
    start = getattr(args, "source_dir", None)
    if start is None and getattr(args, "manifest", None):
        start = args.manifest.parent
    if start is None:
        return None
    patterns = [
        "reviews/*narrator-pronunciation-guide*.md",
        "reviews/*pronunciation*.md",
        "narrator-pronunciation-guide.md",
        "*narrator-pronunciation-guide*.md",
        "world/voice-bible/*pronunciation*.md",
    ]
    cur = Path(start).resolve()
    for _ in range(max_hops):
        for pat in patterns:
            hits = sorted(cur.glob(pat))
            if hits:
                return hits[0]
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _collect_pairs(args: argparse.Namespace) -> List[ChunkPair]:
    if args.manifest:
        pairs = load_manifest(args.manifest)
    else:
        if not args.source_dir.is_dir():
            raise SystemExit(f"--source-dir not found: {args.source_dir}")
        if args.transcripts_dir is not None:
            # Decoupled flow: pair source text with precomputed transcripts; the
            # audio need not be present on the auditing machine.
            pairs = discover_pairs_by_transcripts(
                args.source_dir, args.transcripts_dir, args.audio_dir
            )
        else:
            if not args.audio_dir:
                raise SystemExit("--audio-dir is required when using --source-dir")
            if not args.audio_dir.is_dir():
                raise SystemExit(f"--audio-dir not found: {args.audio_dir}")
            pairs = discover_pairs_by_basename(args.source_dir, args.audio_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    return pairs


def _load_transcript(
    transcripts_dir: Path, chunk_id: str, *, filename: Optional[str] = None
) -> Optional[Transcript]:
    """Load a precomputed transcript written by transcribe_worker.py (or a prior
    audit). The file is the same `<chunk_id>.whisper.json` the audit emits, so the
    schema round-trips exactly. Returns None if it isn't there."""
    import json

    path = transcripts_dir / (filename or f"{chunk_id}.whisper.json")
    if not path.exists():
        return None
    return Transcript.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _collect_tier2_items(report, out_dir: Path, speechmarks_dir, use_speechmarks):
    """Build ``(chunk_report, transcript, marks, duration_s, audio_path, source_text)``
    tuples for the tier-2 phase, reading the transcript the audit just persisted, the
    speechmarks beside the audio, and the chunk source text (needed for the
    trailing-truncation tail check). Tier-2 recomputes nothing from audio here."""
    items = []
    for cr in report.chunks:
        if getattr(cr, "status", "") == "failed":
            continue
        tx = _load_transcript(out_dir / "transcripts", cr.chunk_id)
        audio_path = Path(cr.audio_file) if cr.audio_file else None
        marks = None
        if use_speechmarks and audio_path is not None:
            sm_path = (speechmarks_dir / f"{cr.chunk_id}.speechmarks.json"
                       if speechmarks_dir is not None
                       else speechmark_path_for_audio(audio_path))
            marks = load_speechmarks(sm_path)
        source_text = None
        if cr.source_file:
            try:
                source_text = safe_read_text(Path(cr.source_file))
            except Exception:  # noqa: BLE001 — missing source just disables the tail check
                source_text = None
        items.append((cr, tx, marks, cr.duration_seconds, audio_path, source_text))
    return items


def process_chunk(
    pair: ChunkPair,
    runner: WhisperRunner,
    settings: ReportSettings,
    out_dir: Path,
    *,
    second_pass: bool,
    transcripts_dir: Optional[Path] = None,
    compiled_reverse=None,
    speechmarks_dir: Optional[Path] = None,
    use_speechmarks: bool = True,
) -> ChunkReport:
    chunk = ChunkReport(
        chunk_id=pair.chunk_id,
        source_file=str(pair.source_file),
        audio_file=str(pair.audio_file),
    )

    try:
        if not pair.source_file.exists():
            raise FileNotFoundError(f"source missing: {pair.source_file}")
        # In transcripts-dir mode the audio need not be present on this machine.
        if transcripts_dir is None and not pair.audio_file.exists():
            raise FileNotFoundError(f"audio missing: {pair.audio_file}")

        # ---- Pass 1: transcribe (or load a precomputed transcript) ----
        if transcripts_dir is not None:
            transcript = _load_transcript(transcripts_dir, pair.chunk_id)
            if transcript is None:
                raise FileNotFoundError(
                    f"no transcript at {transcripts_dir / (pair.chunk_id + '.whisper.json')} "
                    f"— run transcribe_worker.py for this shard first"
                )
        else:
            transcript = runner.transcribe(pair.audio_file, pair.chunk_id, second_pass=False)
        if transcript.duration <= 0 and pair.audio_file.exists():
            transcript.duration = audio_duration_seconds(pair.audio_file)
        chunk.duration_seconds = transcript.duration or (
            audio_duration_seconds(pair.audio_file) if pair.audio_file.exists() else 0.0
        )

        # Persist transcript artifacts.
        tx_dir = out_dir / "transcripts"
        tx_dir.mkdir(parents=True, exist_ok=True)
        (tx_dir / f"{pair.chunk_id}.transcript.txt").write_text(
            transcript.text, encoding="utf-8"
        )
        write_json(tx_dir / f"{pair.chunk_id}.whisper.json", transcript.model_dump())

        if not transcript.text.strip():
            chunk.status = "flagged"
            chunk.overall_similarity = 0.0
            chunk.error = "empty_transcript"
            return chunk

        # ---- Pass 2: normalize + align ----
        source_text = safe_read_text(pair.source_file)
        source_units = build_source_units(source_text, compiled_reverse)
        alignment = align_sentences(
            source_units,
            transcript,
            sentence_threshold=settings.sentence_similarity_threshold,
        )
        chunk.overall_similarity = alignment.overall_similarity

        # ---- Pass 3: optional second Whisper + detect ----
        second_transcript: Optional[object] = None
        if second_pass:
            if transcripts_dir is not None:
                # Consensus second pass is optional in the decoupled flow: use a
                # *.whisper.second.json if a worker produced one, else skip.
                second_transcript = _load_transcript(
                    transcripts_dir, pair.chunk_id,
                    filename=f"{pair.chunk_id}.whisper.second.json",
                )
            else:
                try:
                    second_transcript = runner.transcribe(
                        pair.audio_file, pair.chunk_id, second_pass=True
                    )
                    write_json(
                        tx_dir / f"{pair.chunk_id}.whisper.second.json",
                        second_transcript.model_dump(),  # type: ignore[union-attr]
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("second-pass transcription failed for %s: %s", pair.chunk_id, e)
                    second_transcript = None

        issues = detect_issues(
            chunk_id=pair.chunk_id,
            source_units=source_units,
            transcript=transcript,
            alignment=alignment,
            second_transcript=second_transcript,  # type: ignore[arg-type]
            sentence_threshold=settings.sentence_similarity_threshold,
            paragraph_threshold=settings.paragraph_similarity_threshold,
            mangled_low=settings.mangled_low_band,
            mangled_high=settings.mangled_high_band,
            min_missing_phrase_chars=settings.min_missing_phrase_chars,
            repair_confidence_threshold=settings.repair_confidence_threshold,
            compiled_reverse=compiled_reverse,
        )

        # S6: layer Speechify speechmarks (deterministic, Whisper-independent) on
        # top — exact ms localization (timestamp_confidence=speechmark_exact) plus
        # the engine-input presence cross-tab. Silent fallback when a chunk has no
        # speechmark file or it is unparseable: estimates stay Whisper-neighbor.
        marks = None
        if use_speechmarks:
            sm_path = (
                speechmarks_dir / f"{pair.chunk_id}.speechmarks.json"
                if speechmarks_dir is not None
                else speechmark_path_for_audio(pair.audio_file)
            )
            marks = load_speechmarks(sm_path)
            if marks is not None:
                # S6 value-adapter: when a reverse-pronunciation map is loaded, give
                # present_in_value a normalizer so respelled names match (else None →
                # plain per-word matching, unchanged behaviour).
                sm_normalize = (
                    (lambda t: normalize_for_compare(t, compiled_reverse))
                    if compiled_reverse is not None
                    else None
                )
                annotate_issues(issues, marks, normalize=sm_normalize)

        # S1: per-span similarity — score each flag against its OWN window so it
        # carries a span-level pass/fail, not the chunk mean. Only when the window
        # is precise (S6 speechmark_exact or Whisper exact); left None otherwise so
        # we never guess a span score from an estimated neighbour-gap window.
        for iss in issues:
            if iss.source_text and iss.timestamp_confidence in ("speechmark_exact", "exact"):
                gate = (settings.paragraph_similarity_threshold
                        if iss.type == "missing_paragraph"
                        else settings.sentence_similarity_threshold)
                sim = span_similarity(
                    iss.source_text, transcript,
                    start_s=iss.estimated_start_seconds,
                    end_s=iss.estimated_end_seconds,
                    compiled_reverse=compiled_reverse,
                )
                iss.span_similarity = round(sim, 4)
                iss.span_gate = gate
                iss.span_cleared = sim >= gate

        # Localized-garble pass: catch a content-word garble the sentence average
        # diluted above the gate (e.g. a mispronounced/garbled name). Primary
        # detector — raises NEW flags on otherwise-passing sentences. Speechmark-
        # independent (uses the Whisper transcript), so it is robust even when the
        # speechmarks are malformed.
        issues.extend(
            detect_localized_garbles(
                pair.chunk_id,
                source_units,
                transcript,
                compiled_reverse=compiled_reverse,
                min_content_len=3,                    # aggressive tier: catch 3-char drops (e.g. "Gil")
                confirm_transcript=second_transcript,  # consensus gate for aggressive flags (None unless --second-whisper-pass)
                start_index=len(issues),
            )
        )

        chunk.issues = issues
        chunk.status = "flagged" if issues else "passed"
        return chunk

    except Exception as e:  # noqa: BLE001
        chunk.status = "failed"
        chunk.error = f"{type(e).__name__}: {e}"
        logger.error("chunk %s failed: %s", pair.chunk_id, chunk.error)
        if logger.isEnabledFor(10):
            logger.debug("traceback:\n%s", traceback.format_exc())
        return chunk


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verbose:
        logger.setLevel("DEBUG")

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _collect_pairs(args)
    if not pairs:
        logger.error("No chunk pairs discovered. Nothing to do.")
        return 2
    logger.info("Discovered %d chunk pairs.", len(pairs))

    settings = ReportSettings(
        whisper_model=args.model,
        device=args.device,
        language=args.language,
        second_whisper_pass=args.second_whisper_pass,
        compute_type=args.compute_type,
        sentence_similarity_threshold=args.sentence_threshold,
        paragraph_similarity_threshold=args.paragraph_threshold,
        mangled_low_band=args.mangled_low,
        mangled_high_band=args.mangled_high,
        repair_confidence_threshold=args.repair_confidence,
        min_missing_phrase_chars=args.min_missing_phrase_chars,
    )

    whisper_cfg = WhisperConfig(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        beam_size=args.beam_size,
        temperature=args.temperature,
        vad_filter=args.vad,
        word_timestamps=not args.no_word_timestamps,
    )
    runner = WhisperRunner(whisper_cfg)

    # Compare-time pronunciation reversal: respelled names → natural spelling so
    # they don't read as false-positive defects. Auto-discover the guide near the
    # source dir if not passed explicitly.
    compiled_reverse = None
    if not args.no_pronunciation_guide:
        guide = args.pronunciation_guide or _discover_pronunciation_guide(args)
        if guide:
            pairs_rev = load_pronunciation_reverse(guide)
            if pairs_rev:
                compiled_reverse = compile_reverse_pronunciation(pairs_rev)
                logger.info("Pronunciation reverse-map: %d term(s) from %s",
                            len(pairs_rev), guide)

    # Tier-2 failure-memory agent (behind --tier2; OFF by default → all None below).
    memory: Optional[FailureMemory] = None
    tier2_cfg: Optional[Tier2Config] = None
    drift_set: set = set()
    if args.tier2:
        start = getattr(args, "source_dir", None) or (
            args.manifest.parent if getattr(args, "manifest", None) else None)
        mem_dir = args.failure_memory_dir or default_memory_dir(start)
        memory = FailureMemory.load(mem_dir) if mem_dir else FailureMemory()
        tier2_cfg = Tier2Config(
            enabled=True, backend=args.tier2_backend, model=args.tier2_model,
            acoustic_probe=args.tier2_acoustic, concurrency=args.tier2_concurrency,
        )
        drift_set = set(drift_sample([p.chunk_id for p in pairs], tier2_cfg))
        logger.info(
            "Tier-2 ENABLED: %d memory type(s) from %s; drift-sample %d chunk(s); max %d concurrent.",
            len(memory.all()), mem_dir, len(drift_set), tier2_cfg.concurrency,
        )

    report = AudiobookReport(settings=settings)

    # Pass 1: deterministic tier-1 over every chunk (no LLM, fast).
    for pair in tqdm(pairs, desc="Auditing chunks", unit="chunk"):
        chunk_report = process_chunk(
            pair, runner, settings, out_dir,
            second_pass=args.second_whisper_pass,
            transcripts_dir=args.transcripts_dir,
            compiled_reverse=compiled_reverse,
            speechmarks_dir=args.speechmarks_dir,
            use_speechmarks=not args.no_speechmarks,
        )
        report.chunks.append(chunk_report)

    # Pass 2 (optional): tier-2 failure-memory agent over the triaged chunks, with
    # BOUNDED CONCURRENCY (at most --tier2-concurrency claude calls at once — the
    # clamp that keeps memory bounded). Runs before the reports are written so the
    # per-chunk + combined + summary include any tier-2 flags.
    if tier2_cfg is not None and tier2_cfg.enabled:
        items = _collect_tier2_items(report, out_dir, args.speechmarks_dir,
                                     not args.no_speechmarks)
        telem = run_tier2_phase(items, memory, tier2_cfg, drift_set=drift_set)
        logger.info("Tier-2: investigated %d chunk(s), added %d flag(s) (max %d concurrent).",
                    telem["investigated"], telem["flags"], telem["concurrency"])
        # End-of-run ISSUE-TYPE REPORT: surface issue_types the agent proposed that
        # aren't yet valid IssueType literals (coerced at runtime, never mutated live).
        # A human promotes recurring valid ones into models.IssueType between runs.
        mism = telem.get("type_mismatches") or []
        if mism:
            from collections import Counter
            unknown = Counter(m["proposed_issue_type"] for m in mism
                              if m.get("reason") == "unknown_issue_type" and m.get("proposed_issue_type"))
            errors = [m for m in mism if m.get("reason") == "flag_error"]
            logger.warning(
                "Tier-2 ISSUE-TYPE REPORT: %d unknown issue_type(s) %s; %d flag error(s). "
                "Promote recurring valid ones into models.IssueType. See tier2_type_report.json.",
                sum(unknown.values()), dict(unknown), len(errors))
            write_json(out_dir / "tier2_type_report.json", {
                "unknown_issue_type_counts": dict(unknown),
                "flag_error_count": len(errors),
                "records": mism,
            })

    for chunk_report in report.chunks:
        try:
            write_chunk_report(out_dir, chunk_report)
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to write per-chunk report for %s: %s", chunk_report.chunk_id, e)

    update_summary(report)
    write_combined(out_dir, report)
    write_markdown_summary(out_dir, report)

    # After all chunks are audited, optionally assemble each chapter's audio into a
    # separate completed-output folder (all audited chapters, regardless of flags).
    if args.completed_dir is not None:
        pairs = [(c.chunk_id, c.audio_file) for c in report.chunks]
        done = assemble_completed_chapters(pairs, args.completed_dir, log=logger.info)
        logger.info("Completed-chapter assembly: %d chapter(s) -> %s", len(done), args.completed_dir)

    s = report.summary
    logger.info(
        "Done. %d chunks: %d passed, %d flagged, %d failed (repair=%d, review=%d).",
        s.chunks_total, s.chunks_passed, s.chunks_flagged, s.chunks_failed,
        s.needs_repair_count, s.needs_human_review_count,
    )
    return 0
