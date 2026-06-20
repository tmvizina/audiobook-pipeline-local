#!/usr/bin/env python3
"""
repair_executor.py

End-to-end orchestrator for audiobook chapter audio repair.

Pipeline:
    parse_repair_report → repair_plan.json
        ↓
    generate_speechify_repairs (or queue) → raw repair MP3s
        ↓
    normalize_repair_audio → WAVs ready for splicing
        ↓
    patch_audio → chapter_XX_repaired_vNNN.wav (+ alignment sidecar)
        ↓
    run_whisper_validation → full + windowed transcripts
        ↓
    grade_repair_effectiveness → per-issue grades, final reports

Modes
-----
    --dry-run         (default) build the plan, do nothing destructive
    --execute         run the full pipeline
    --generate-only   parse + generate (writes texts and queues / raw audio)
    --patch-only      assume generation done; normalize + patch + validate + grade
    --validate-only   patched file already exists; just Whisper + grade
    --full-repair     alias for --execute

The dry-run plan is always written to <out>/repair_plan.json so the user can
inspect it before running with --execute.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

# Windows consoles default to cp1252, which can't encode the → / … in progress
# logs and crashes mid-run. Force UTF-8 on stdout/stderr before anything prints.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# Make sibling modules importable when invoked as a script
sys.path.insert(0, str(Path(__file__).parent))

from _common import (  # noqa: E402
    RepairIssue, RepairPlan, OutputLayout,
    have_ffmpeg, read_json, write_json,
    info, warn, err, now_iso,
)
from parse_repair_report import parse_report          # noqa: E402
from generate_speechify_repairs import (              # noqa: E402
    load_config, SpeechifyGenerator, generate_for_issues,
)
from normalize_repair_audio import normalize_for_issues   # noqa: E402
from patch_audio import patch_chapter, DEFAULT_CROSSFADE_SECONDS  # noqa: E402
from run_whisper_validation import validate_repairs, DEFAULT_MODEL as DEFAULT_WHISPER  # noqa: E402
from grade_repair_effectiveness import grade_all, write_reports   # noqa: E402
from llm_judge import (  # noqa: E402
    JudgeConfig, judge_prepatch, judge_postpatch, DEFAULT_MODEL as DEFAULT_JUDGE_MODEL,
)


# ---------------------------------------------------------------------------
# Logging — execution log (json + md)
# ---------------------------------------------------------------------------

def write_execution_log(layout: OutputLayout, plan: dict, events: list[dict]) -> None:
    json_path = layout.logs_dir / "repair_execution_log.json"
    md_path = layout.logs_dir / "repair_execution_log.md"
    write_json(json_path, {
        "chapter_id": plan.get("chapter_id"),
        "generated_at": now_iso(),
        "events": events,
        "plan_snapshot": plan,
    })
    lines = [f"# Execution log — {plan.get('chapter_id')}", ""]
    lines.append(f"*Generated {now_iso()}*")
    lines.append("")
    for ev in events:
        ts = ev.get("timestamp", "?")
        msg = ev.get("message", "")
        kind = ev.get("kind", "info").upper()
        lines.append(f"- [{ts}] **{kind}** — {msg}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# LLM judge hooks (over Whisper evidence — see llm_judge.py)
# ---------------------------------------------------------------------------

def pre_patch_veto(issues: list[RepairIssue], judge_cfg: JudgeConfig, log) -> int:
    """Before generating/patching, ask the judge whether each flagged INSERT is
    already present in the existing audio's transcript. Confidently-present ones
    are skipped (the second layer of the anti-duplication guard). Best-effort:
    only acts where there's enough transcript to reason over; never blocks."""
    vetoed = 0
    for it in issues:
        # Only the insert path can duplicate; only still-actionable issues, and
        # only when we have a non-trivial observed transcript to judge.
        if it.status != "planned" or it.patch_strategy != "insert":
            continue
        observed = (it.observed_text or "").strip()
        if len(observed) < 25:
            continue
        v = judge_prepatch(
            {"source_text": it.repair_text or it.expected_text, "pre_transcript": observed},
            judge_cfg,
        )
        it.llm_verdict = f"pre:{v.verdict}"
        it.llm_recommended_action = v.recommended_action
        it.llm_rationale = v.rationale
        if v.verdict == "present":
            it.status = "ignored"
            it.add_warning(
                f"LLM pre-patch veto: line already present — skipped to avoid "
                f"duplicating it ({v.rationale})"
            )
            vetoed += 1
    if vetoed:
        log("info", f"LLM pre-patch veto: skipped {vetoed} likely-duplicate insert(s)")
    return vetoed


def post_patch_judge(issues: list[RepairIssue], layout: OutputLayout,
                     judge_cfg: JudgeConfig, log) -> int:
    """After Whisper re-transcribed the patched windows, judge each repair and
    fold the verdict into the grade: a doubled word/sentence overrides to F +
    needs_human_listen (the patch made it worse); still_missing caps the grade."""
    judged = flagged = 0
    for it in issues:
        if it.status not in {"validated", "graded"}:
            continue
        win = layout.windows_dir / f"{it.issue_id}_window_whisper.json"
        if not win.exists():
            continue
        try:
            wt = read_json(win)
        except Exception:  # noqa: BLE001
            continue
        v = judge_postpatch(
            {"source_text": it.repair_text or it.expected_text,
             "post_transcript": wt.get("text", "")},
            judge_cfg,
        )
        it.llm_verdict = v.verdict
        it.llm_recommended_action = v.recommended_action
        it.llm_rationale = v.rationale
        judged += 1
        if v.verdict in {"doubled_word", "doubled_sentence"}:
            it.post_repair_grade = "F"
            it.needs_human_listen = True
            it.add_warning(f"LLM judge: {v.verdict} — {v.rationale} (recommend rollback)")
            flagged += 1
        elif v.verdict == "still_missing":
            it.needs_human_listen = True
            if it.post_repair_grade in {"A", "B"}:
                it.post_repair_grade = "C"
            it.add_warning(f"LLM judge: still_missing — {v.rationale}")
    if judged:
        log("info", f"LLM judge reviewed {judged} repair(s); flagged {flagged} as doubled/duplicated")
    return flagged


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_plan(
    issues: list[RepairIssue],
    *,
    chapter_id: str,
    source_text_file: Path,
    original_audio_file: Path,
    chunk_manifest_file: Path,
    qa_report_file: Path,
    out_dir: Path,
    patched_audio_file: Path,
) -> dict:
    plan = RepairPlan(
        chapter_id=chapter_id,
        source_text_file=str(source_text_file),
        original_audio_file=str(original_audio_file),
        chunk_manifest_file=str(chunk_manifest_file),
        qa_report_file=str(qa_report_file),
        patched_audio_file=str(patched_audio_file),
        out_dir=str(out_dir),
        generated_at=now_iso(),
        issues=issues,
    )
    return plan.to_dict()


def derive_chapter_id(issues: list[RepairIssue], fallback: str = "chapter") -> str:
    for i in issues:
        if i.chapter_id:
            return i.chapter_id
    return fallback


def _voice_model_from_manifest(manifest_path: Path) -> tuple[str, str]:
    """Return the (voice_id, model) that main generation recorded in the manifest.

    The generator writes the actual voice + model used onto each chunk's
    `speechify` block (`speechify_lite.generate_chunk`). Repairs must regenerate
    defective passages in the SAME voice as the surrounding audio, so we read the
    most common recorded voice/model across generated chunks and align to it.
    Returns ("", "") when the manifest records no voice (nothing generated yet).
    """
    from collections import Counter
    try:
        data = read_json(Path(manifest_path))
    except Exception:
        return "", ""
    voices: "Counter[str]" = Counter()
    models: "Counter[str]" = Counter()
    for ch in data.get("chunks", []):
        sp = ch.get("speechify") or {}
        if sp.get("voice_id"):
            voices[sp["voice_id"]] += 1
        if sp.get("model"):
            models[sp["model"]] += 1
    voice = voices.most_common(1)[0][0] if voices else ""
    model = models.most_common(1)[0][0] if models else ""
    return voice, model


def run(
    *,
    chunk_manifest: Path,
    qa_report: Path,
    source_text: Path,
    chapter_audio: Path,
    out_dir: Path,
    chapter_id: str = "",
    mode: str = "dry_run",
    speechify_config: Path | None = None,
    voice_override: str = "",
    model_override: str = "",
    offline: bool = False,
    whisper_model: str = DEFAULT_WHISPER,
    crossfade_seconds: float = DEFAULT_CROSSFADE_SECONDS,
    manual_audio_dir: Path | None = None,
    use_llm_judge: bool = True,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_backend: str = "auto",
    paragraph_coalesce: bool = True,
) -> int:
    """Run the orchestrator. Returns process exit code."""
    if not have_ffmpeg() and mode not in {"dry_run", "generate_only"}:
        err("ffmpeg / ffprobe required for normalize/patch/validate steps")
        return 2

    layout = OutputLayout(out_dir)
    layout.ensure()
    events: list[dict] = []

    def log(kind: str, msg: str) -> None:
        events.append({"timestamp": now_iso(), "kind": kind, "message": msg})
        if kind == "warn":
            warn(msg)
        elif kind == "error":
            err(msg)
        else:
            info(msg)

    # Step 1: parse the QA report
    log("info", f"Parsing QA report: {qa_report}")
    issues = parse_report(qa_report, chapter_id=chapter_id)
    if not chapter_id:
        chapter_id = derive_chapter_id(issues, fallback="chapter")
    log("info", f"Chapter ID resolved to: {chapter_id}")
    log("info", f"Parsed {len(issues)} issue(s). "
        f"planned={sum(1 for i in issues if i.status=='planned')}, "
        f"needs_review={sum(1 for i in issues if i.status=='needs_review')}, "
        f"ignored={sum(1 for i in issues if i.status=='ignored')}")

    # LLM judge config (reused by the pre- and post-patch hooks). When the judge
    # backend can't authenticate (e.g. `claude` not logged in) the hooks degrade
    # gracefully — repairs still run, just unjudged.
    judge_cfg = JudgeConfig(backend=judge_backend, model=judge_model)
    if use_llm_judge and mode in {"execute", "full_repair", "generate_only"}:
        log("info", f"LLM pre-patch veto (backend={judge_backend}, model={judge_model})")
        pre_patch_veto(issues, judge_cfg, log)

    # Paragraph-coalesce: merge narrow per-sentence repairs in each paragraph into
    # one paragraph-level replace (regenerate the whole paragraph, overwrite its
    # audio span). Runs only for modes that generate, BEFORE the plan/generation
    # so both reflect the coalesced issues. Degrades to per-sentence on any error.
    if paragraph_coalesce and mode in {"execute", "full_repair", "generate_only"}:
        log("info", "Paragraph-coalesce step")
        try:
            from paragraph_coalesce import coalesce_into_paragraphs
            issues = coalesce_into_paragraphs(
                issues,
                source_text_path=source_text,
                chapter_audio=chapter_audio,
                chapter_id=chapter_id,
                whisper_model=whisper_model,
                log=log,
            )
        except Exception as e:  # noqa: BLE001
            log("warn", f"paragraph-coalesce failed ({e}); proceeding with per-sentence issues")

    # Where the patched chapter will end up (for the plan; the actual filename
    # is auto-versioned at patch time)
    intended_patched = layout.patched_dir / f"{chapter_id}_repaired_v001.wav"

    plan = build_plan(
        issues,
        chapter_id=chapter_id,
        source_text_file=source_text,
        original_audio_file=chapter_audio,
        chunk_manifest_file=chunk_manifest,
        qa_report_file=qa_report,
        out_dir=out_dir,
        patched_audio_file=intended_patched,
    )
    plan_path = out_dir / "repair_plan.json"
    write_json(plan_path, plan)
    log("info", f"Wrote {plan_path}")

    if mode == "dry_run":
        log("info", "Dry run complete — no audio was modified.")
        write_execution_log(layout, plan, events)
        return 0

    # Step 2: generation
    if mode in {"execute", "full_repair", "generate_only"}:
        log("info", "Generation step")
        generator = None
        if not offline:
            cfg = load_config(speechify_config)
            if cfg is None:
                log("warn", "No Speechify config found — generation will go to queue.")
            else:
                # Patched passages MUST use the same voice/model as the original
                # generation. Precedence: explicit override > voice recorded in the
                # manifest by main generation > whatever the config defaults to.
                man_voice, man_model = _voice_model_from_manifest(chunk_manifest)
                resolved_voice = voice_override or man_voice or cfg.voice_id
                resolved_model = model_override or man_model or cfg.model
                if resolved_voice != cfg.voice_id or resolved_model != cfg.model:
                    log("info",
                        f"Aligning repair voice to main generation: "
                        f"{resolved_voice}@{resolved_model} "
                        f"(config default was {cfg.voice_id}@{cfg.model}).")
                cfg.voice_id = resolved_voice
                cfg.model = resolved_model
                try:
                    generator = SpeechifyGenerator(cfg)
                    log("info", f"Using generator: {generator.name()}")
                except RuntimeError as e:
                    log("warn", f"Speechify init failed: {e}")
                    generator = None
        issues, queue = generate_for_issues(issues, layout, generator)
        if queue:
            qpath = out_dir / "speechify_regen_queue.json"
            write_json(qpath, {"created_at": now_iso(), "items": queue})
            log("warn", f"{len(queue)} item(s) queued at {qpath}")
        if generator and hasattr(generator, "close"):
            generator.close()  # type: ignore[attr-defined]
        plan["issues"] = [i.to_dict() for i in issues]
        write_json(plan_path, plan)

    if mode == "generate_only":
        log("info", "Generate-only mode complete.")
        write_execution_log(layout, plan, events)
        return 0

    # Step 3: normalize
    if mode in {"execute", "full_repair", "patch_only"}:
        log("info", "Normalize step")
        issues = normalize_for_issues(
            issues, layout, chapter_audio,
            manual_audio_dir=manual_audio_dir,
        )
        plan["issues"] = [i.to_dict() for i in issues]
        write_json(plan_path, plan)

    # Step 4: patch
    if mode in {"execute", "full_repair", "patch_only"}:
        log("info", "Patch step")
        try:
            patched_path, alignment = patch_chapter(
                chapter_audio, issues, layout, chapter_id,
                crossfade=crossfade_seconds,
                chunk_manifest_path=chunk_manifest,
            )
            plan["patched_audio_file"] = str(patched_path)
            plan["issues"] = [i.to_dict() for i in issues]
            write_json(plan_path, plan)
            log("info", f"Patched audio: {patched_path}")
        except Exception as e:
            log("error", f"Patch failed: {e}")
            write_execution_log(layout, plan, events)
            return 2
    else:
        # validate_only: use the most recent patched file
        existing = sorted(layout.patched_dir.glob(f"{chapter_id}_repaired_v*.wav"))
        if not existing:
            log("error", "validate_only: no patched file found to validate")
            write_execution_log(layout, plan, events)
            return 2
        patched_path = existing[-1]
        log("info", f"Validating existing patched file: {patched_path}")

    # Step 5: Whisper validation
    if mode in {"execute", "full_repair", "patch_only", "validate_only"}:
        log("info", f"Whisper validation step ({whisper_model})")
        align_sidecar = patched_path.with_suffix(".alignment.json")
        alignment = read_json(align_sidecar) if align_sidecar.exists() else None
        _full, issues, warnings = validate_repairs(
            patched_path, issues, layout, chapter_id,
            model_name=whisper_model, alignment=alignment,
        )
        for w in warnings:
            log("warn", w)
        plan["issues"] = [i.to_dict() for i in issues]
        write_json(plan_path, plan)

    # Step 6: grade + final reports
    if mode in {"execute", "full_repair", "patch_only", "validate_only"}:
        log("info", "Grading step")
        source_text_str = source_text.read_text(encoding="utf-8", errors="replace")
        issues = grade_all(issues, layout, source_text_str)
        # LLM judge over the patched-window transcripts — overrides the fuzzy
        # grade when it sees a doubled word/sentence (recommend rollback).
        if use_llm_judge:
            log("info", f"LLM post-patch judge (backend={judge_backend}, model={judge_model})")
            post_patch_judge(issues, layout, judge_cfg, log)
        plan["issues"] = [i.to_dict() for i in issues]
        write_json(plan_path, plan)
        upstream = {
            "source_text_file": str(source_text),
            "original_audio_file": str(chapter_audio),
            "chunk_manifest_file": str(chunk_manifest),
            "qa_report_file": str(qa_report),
        }
        md_path, json_path = write_reports(
            issues, layout, chapter_id, patched_path, upstream,
        )
        log("info", f"Report: {md_path}")
        log("info", f"Report: {json_path}")

    write_execution_log(layout, plan, events)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="repair_executor.py",
        description="Execute targeted audiobook chapter audio repairs.",
    )
    p.add_argument("--manifest", type=Path, required=True,
                   help="Path to chunk_manifest.json from audiobook-text-prep-chunker.")
    p.add_argument("--qa-report", type=Path, required=True,
                   help="Path to the QA Markdown report with embedded user decisions.")
    p.add_argument("--source-text", type=Path, required=True,
                   help="Path to the chapter source .txt file.")
    p.add_argument("--audio", type=Path, required=True,
                   help="Path to the existing chapter audio file (read-only).")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory (e.g. audiobook_repairs/chapter_05).")
    p.add_argument("--chapter-id", default="",
                   help="Optional explicit chapter ID (auto-derived from issue IDs otherwise).")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="(default) Plan only; do not touch audio or call Speechify.")
    mode.add_argument("--execute", action="store_true",
                      help="Run the full pipeline end-to-end.")
    mode.add_argument("--full-repair", action="store_true",
                      help="Alias for --execute.")
    mode.add_argument("--generate-only", action="store_true",
                      help="Stop after the Speechify generation step.")
    mode.add_argument("--patch-only", action="store_true",
                      help="Skip generation; normalize + patch + validate + grade.")
    mode.add_argument("--validate-only", action="store_true",
                      help="Patched file already exists; Whisper + grade only.")

    p.add_argument("--speechify-config", type=Path, default=None,
                   help="Path to Speechify config JSON.")
    p.add_argument("--voice", default="",
                   help="Voice id for regenerated repair audio. Overrides both the "
                        "manifest-recorded voice and the config. Leave unset to match "
                        "the voice main generation used (read from the manifest).")
    p.add_argument("--model", default="",
                   help="Speechify model for repair audio. Overrides manifest + config; "
                        "leave unset to match the model main generation used.")
    p.add_argument("--offline", action="store_true",
                   help="Skip Speechify API calls; queue them instead.")
    p.add_argument("--whisper-model", default=DEFAULT_WHISPER,
                   help=f"Whisper model name (default: {DEFAULT_WHISPER}).")
    p.add_argument("--crossfade-seconds", type=float, default=DEFAULT_CROSSFADE_SECONDS,
                   help=f"Crossfade length at every splice (default: {DEFAULT_CROSSFADE_SECONDS}s).")
    p.add_argument("--manual-audio-dir", type=Path, default=None,
                   help="Directory with user-supplied repair clips for 'manual' decisions.")
    p.add_argument("--no-llm-judge", action="store_true",
                   help="Disable the LLM judge (pre-patch veto + post-patch verdict). "
                        "By default the judge runs via `claude -p` using the machine's "
                        "Claude Code login (no API key); it degrades gracefully if not logged in.")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                   help=f"Judge model alias/name (default: {DEFAULT_JUDGE_MODEL}). opus | sonnet | haiku.")
    p.add_argument("--judge-backend", default="auto", choices=["auto", "claude-cli", "anthropic", "off"],
                   help="Judge backend (default auto: claude CLI > ANTHROPIC_API_KEY SDK > off).")
    p.add_argument("--paragraph-coalesce", dest="paragraph_coalesce", action="store_true", default=True,
                   help="(default ON) Merge per-sentence repairs into one paragraph-level "
                        "replace per paragraph: regenerate the whole paragraph and overwrite "
                        "its audio span. Avoids truncated lone-sentence regens and overlapping splices.")
    p.add_argument("--no-paragraph-coalesce", dest="paragraph_coalesce", action="store_false",
                   help="Disable paragraph-coalesce; repair each flagged sentence individually (legacy).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Resolve mode
    if args.execute or args.full_repair:
        mode = "execute"
    elif args.generate_only:
        mode = "generate_only"
    elif args.patch_only:
        mode = "patch_only"
    elif args.validate_only:
        mode = "validate_only"
    else:
        mode = "dry_run"

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        return run(
            chunk_manifest=args.manifest,
            qa_report=args.qa_report,
            source_text=args.source_text,
            chapter_audio=args.audio,
            out_dir=args.out,
            chapter_id=args.chapter_id,
            mode=mode,
            speechify_config=args.speechify_config,
            voice_override=args.voice,
            model_override=args.model,
            offline=args.offline,
            whisper_model=args.whisper_model,
            crossfade_seconds=args.crossfade_seconds,
            manual_audio_dir=args.manual_audio_dir,
            use_llm_judge=not args.no_llm_judge,
            judge_model=args.judge_model,
            judge_backend=args.judge_backend,
            paragraph_coalesce=args.paragraph_coalesce,
        )
    except KeyboardInterrupt:
        err("Interrupted.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
