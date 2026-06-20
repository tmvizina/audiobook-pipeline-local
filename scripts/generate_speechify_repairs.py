#!/usr/bin/env python3
"""
generate_speechify_repairs.py

For each RepairIssue whose decision needs new TTS audio
(regenerate/replace/insert), write the repair text to a .txt file under
`repairs/text/<chapter>/<issue_id>.txt`, then synthesize it via Speechify
into `repairs/audio_raw/<chapter>/<issue_id>.mp3`.

If Speechify access isn't available (no key, no network, repeated 429s, or
the user passed --offline), we write a `speechify_regen_queue.json` listing
exactly which texts to generate later, with their target output paths. The
user can fill those files in by hand and re-run the executor with
`--patch-only`.

Generator protocol
------------------
The synthesizer is wrapped in a tiny `Generator` protocol so a future
ElevenLabs / OpenAI / etc. backend can be swapped in without changes elsewhere.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

from _common import (
    RepairIssue, OutputLayout,
    write_json, read_json, info, warn, err, now_iso,
)
from speechmark_repair import generate_best_of_n

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Match the production / model-test client (speechify_lite): the /v1/audio/speech
# endpoint with an explicit audio_format. The old /v1/audio/stream endpoint (and
# the implicit WAV-in-.mp3 it returned) produced worse audio.
SPEECHIFY_URL = "https://api.speechify.ai/v1/audio/speech"

DEFAULT_VOICE_ID = "john-rhys-davies"
DEFAULT_MODEL = "simba-3.0"  # match the model-test/production client; simba-english is the older, worse model
DEFAULT_LANGUAGE = "en-US"


@dataclass
class SpeechifyConfig:
    api_key: str
    voice_id: str = DEFAULT_VOICE_ID
    model: str = DEFAULT_MODEL
    language: str = DEFAULT_LANGUAGE
    request_delay: float = 1.0
    timeout: float = 180.0
    url: str = SPEECHIFY_URL  # override per Speechify account / endpoint variant
    # New-format request knobs (mirror speechify_lite, the model-test/production
    # client). audio_format="mp3" avoids the WAV-in-.mp3 the old endpoint returned;
    # loudness/text normalization default OFF (master downstream) to match the book.
    audio_format: Optional[str] = "mp3"            # mp3 | ogg | aac | wav | None (API default wav)
    loudness_normalization: Optional[bool] = None
    text_normalization: Optional[bool] = None


def load_config(path: Path | None) -> SpeechifyConfig | None:
    """Load Speechify config. Priority:
        1. --speechify-config <path> (JSON)
        2. ~/.speechify/config.json (JSON)
        3. SPEECHIFY_API_KEY env var (key only; rest defaulted)
    Returns None if no key can be found.
    """
    if path and path.exists():
        cfg = read_json(path)
        # Allow the key to be absent from the file and pulled from the env var
        # so secrets don't have to live in a JSON file.
        api_key = cfg.get("api_key") or os.environ.get("SPEECHIFY_API_KEY", "")
        if not api_key:
            return None
        return SpeechifyConfig(
            api_key=api_key,
            voice_id=cfg.get("voice_id", DEFAULT_VOICE_ID),
            model=cfg.get("model", DEFAULT_MODEL),
            language=cfg.get("language", DEFAULT_LANGUAGE),
            request_delay=float(cfg.get("request_delay", 1.0)),
            timeout=float(cfg.get("timeout", 180.0)),
            url=cfg.get("url", SPEECHIFY_URL),
            audio_format=cfg.get("audio_format", "mp3"),
            loudness_normalization=cfg.get("loudness_normalization"),
            text_normalization=cfg.get("text_normalization"),
        )
    home_cfg = Path.home() / ".speechify" / "config.json"
    if home_cfg.exists():
        return load_config(home_cfg)
    env_key = os.environ.get("SPEECHIFY_API_KEY", "").strip()
    if env_key:
        return SpeechifyConfig(api_key=env_key)
    return None


# ---------------------------------------------------------------------------
# Generator protocol + Speechify impl
# ---------------------------------------------------------------------------

class Generator(Protocol):
    def synthesize(self, text: str) -> bytes: ...
    def synthesize_with_marks(self, text: str): ...  # -> (audio_bytes, speech_marks | None)
    def name(self) -> str: ...


def _extract_audio_and_marks(body: bytes):
    """Unwrap a Speechify /v1/audio/speech response — ported verbatim in behavior
    from the production client (speechify_lite) so the repair call path matches
    the model-test/production format. Returns
    ``(audio_bytes, speech_marks_or_None, billable_or_None)``. Handles the JSON
    envelope ``{audio_data, speech_marks, billable_characters_count}`` and the
    raw-audio fast paths (RIFF / ID3 / MPEG frame sync)."""
    if not body:
        return body, None, None
    if body[:4] == b"RIFF" or body[:3] == b"ID3":
        return body, None, None
    if len(body) >= 2 and body[0] == 0xFF and (body[1] & 0xE0) == 0xE0:
        return body, None, None
    if body[:1] in (b"{", b"["):
        try:
            envelope = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return body, None, None
        if not isinstance(envelope, dict):
            return body, None, None
        b64 = envelope.get("audio_data") or envelope.get("audioData") or envelope.get("audio")
        if not b64:
            raise RuntimeError(
                "Speechify JSON response did not contain an audio_data field; "
                f"keys present: {list(envelope)}"
            )
        try:
            audio = base64.b64decode(b64)
        except (ValueError, TypeError) as e:
            raise RuntimeError(f"Speechify audio_data is not valid base64: {e}")
        marks = envelope.get("speech_marks") or envelope.get("speechMarks")
        billable = envelope.get("billable_characters_count") or envelope.get("billable_characters")
        return audio, marks, billable
    return body, None, None


class SpeechifyGenerator:
    def __init__(self, config: SpeechifyConfig, retries: int = 5) -> None:
        try:
            import httpx  # local import so the module loads without httpx
        except ImportError as e:
            raise RuntimeError(
                "httpx is required for Speechify generation. "
                "Install with: pip install httpx"
            ) from e
        self._httpx = httpx
        self.config = config
        self.retries = retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(config.timeout, connect=30.0),
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
        )

    def name(self) -> str:
        return f"speechify:{self.config.voice_id}@{self.config.model}"

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def synthesize(self, text: str) -> bytes:
        """Audio bytes only (backward-compatible)."""
        audio, _marks = self.synthesize_with_marks(text)
        return audio

    def synthesize_with_marks(self, text: str):
        """Single-call synthesize in the NEW format (matches speechify_lite / the
        model test): POST /v1/audio/speech with ``audio_format`` + ``options`` and
        unwrap the JSON envelope, returning ``(audio_bytes, speech_marks_or_None)``.

        ``speech_marks`` are Speechify's own per-word timings for THIS regenerated
        candidate (None when the response is raw audio or omits them). Caller is
        responsible for chunking long text; repair texts should be short.
        """
        payload: dict = {
            "input": text,
            "voice_id": self.config.voice_id,
            "model": self.config.model,
        }
        if self.config.language:
            payload["language"] = self.config.language
        if self.config.audio_format:
            payload["audio_format"] = self.config.audio_format
        opts: dict = {}
        if self.config.loudness_normalization is not None:
            opts["loudness_normalization"] = self.config.loudness_normalization
        if self.config.text_normalization is not None:
            opts["text_normalization"] = self.config.text_normalization
        if opts:
            payload["options"] = opts

        for attempt in range(self.retries + 1):
            try:
                resp = self._client.post(self.config.url, json=payload)
            except self._httpx.HTTPError as e:
                if attempt < self.retries:
                    delay = min(60.0, 2.0 ** attempt) * 0.75
                    warn(f"Network error ({e}); retrying in {delay:.1f}s")
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Network error after {self.retries} retries: {e}")

            if resp.status_code == 200:
                body = resp.content
                if not body:
                    raise RuntimeError("Empty Speechify response")
                audio, marks, _billable = _extract_audio_and_marks(body)
                if self.config.request_delay > 0:
                    time.sleep(self.config.request_delay)
                return audio, marks
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < self.retries:
                    # 429s get up to ~3 min, 5xx up to ~1 min
                    cap = 180.0 if resp.status_code == 429 else 60.0
                    delay = min(cap, 2.0 ** attempt) * 0.75
                    warn(f"Speechify HTTP {resp.status_code}; retry "
                         f"{attempt+1}/{self.retries} after {delay:.1f}s")
                    time.sleep(delay)
                    continue
            raise RuntimeError(
                f"Speechify HTTP {resp.status_code}: {resp.text[:300]}"
            )
        raise RuntimeError("synthesize: exhausted retries unexpectedly")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def issues_needing_generation(issues: list[RepairIssue]) -> list[RepairIssue]:
    return [
        i for i in issues
        if i.decision in {"regenerate", "replace", "insert"}
        and i.status == "planned"
        and not i.repair_audio_path  # manual decisions bypass this
    ]


def generate_for_issues(
    issues: list[RepairIssue],
    layout: OutputLayout,
    generator: Generator | None,
    *,
    best_of_n: int = 4,
    best_of_retries: int = 0,
) -> tuple[list[RepairIssue], list[dict]]:
    """Write repair texts, then synthesize each.

    Returns (updated_issues, queue_entries_for_failed_or_skipped).
    """
    chapter = issues[0].chapter_id if issues else "chapter_unknown"
    text_chap_dir = layout.text_dir / chapter
    audio_chap_dir = layout.audio_raw_dir / chapter
    text_chap_dir.mkdir(parents=True, exist_ok=True)
    audio_chap_dir.mkdir(parents=True, exist_ok=True)

    queue: list[dict] = []
    target = issues_needing_generation(issues)
    info(f"Generation step: {len(target)} issue(s) need fresh TTS audio.")

    for issue in target:
        # Always write the text file, even if we'll skip generation. The user
        # may inspect it or fill in audio manually.
        gen_text = (issue.repair_text or issue.expected_text or "").strip()
        text_path = text_chap_dir / f"{issue.issue_id}.txt"
        text_path.write_text(issue.repair_text or issue.expected_text or "",
                             encoding="utf-8")
        audio_path = audio_chap_dir / f"{issue.issue_id}.mp3"
        issue.raw_audio_path = str(audio_path)

        # Blank/whitespace repair text (e.g. a repeated_text "trim to silence") is
        # not synthesizable — Speechify rejects empty input (HTTP 400). These are
        # delete-from-middle operations the patcher can't safely do, so skip
        # generation and surface for review instead of crashing the chapter.
        if not gen_text:
            issue.status = "skipped_blank_text"
            issue.error = ("blank repair text (e.g. repeated_text trim) — not "
                           "synthesizable; needs manual edit or delete")
            issue.raw_audio_path = ""
            warn(f"  {issue.issue_id}: blank repair text — skipping generation (needs review)")
            continue

        if generator is None:
            issue.status = "queued_for_generation"
            queue.append({
                "issue_id": issue.issue_id,
                "repair_text_file": str(text_path),
                "recommended_output_file": str(audio_path),
                "voice_id": "(no speechify config — supply manually)",
                "notes": ("Generate this text in your preferred TTS and place "
                          "the MP3 at recommended_output_file. Then re-run with "
                          "--patch-only."),
            })
            continue

        try:
            # S3 Change A: draw up to best_of_n candidates (default 4; serial) and
            # select the best by its speech marks — completeness (every requested
            # word rendered) over a difflib-orthogonal signal, rejecting doubled
            # takes. Stops early on the first accepted take; only triaged-for-repair
            # issues reach here, so 4x applies to real defects, not the whole book.
            result = generate_best_of_n(
                generator, gen_text, n=best_of_n, retries=best_of_retries,
            )
            audio_bytes = result["audio"]
            speech_marks = result["marks"]
            audio_path.write_bytes(audio_bytes)
            issue.status = "generated"
            msg = (f"  {issue.issue_id}: generated ({len(audio_bytes)} bytes)"
                   f" [best-of-{best_of_n}: draws={result['draws_used']} "
                   f"accepted={result['accepted']} chose #{result['chosen_index'] + 1}]")
            # Persist the chosen candidate's speechmarks (when present) + a QA read.
            # CANDIDATE signals (generation metadata, not a re-listen) — ranking/QA
            # only; the patch still gates on Whisper + the ear downstream.
            if speech_marks is not None:
                marks_path = audio_chap_dir / f"{issue.issue_id}.speechmarks.json"
                marks_path.write_text(json.dumps(speech_marks, ensure_ascii=False), encoding="utf-8")
                sc = result["candidates"][result["chosen_index"]]
                msg += f"; completeness={sc['completeness']:.2f} doubled={sc['doubled']}"
                bounds = sc.get("content_bounds_ms")
                if bounds:
                    msg += f" content=[{bounds[0]},{bounds[1]}]ms"
            # When we actually drew >1 candidate, record why this one was chosen.
            if result["draws_used"] > 1:
                write_json(audio_chap_dir / f"{issue.issue_id}.selection.json", {
                    "issue_id": issue.issue_id,
                    "best_of_n": best_of_n,
                    "retries": best_of_retries,
                    "draws_used": result["draws_used"],
                    "chosen_index": result["chosen_index"],
                    "accepted": result["accepted"],
                    "candidates": result["candidates"],
                })
            info(msg)
        except Exception as e:
            issue.error = f"generation: {type(e).__name__}: {e}"
            issue.status = "queued_for_generation"
            warn(f"  {issue.issue_id}: generation failed ({e}); queued for retry")
            queue.append({
                "issue_id": issue.issue_id,
                "repair_text_file": str(text_path),
                "recommended_output_file": str(audio_path),
                "voice_id": getattr(generator, "config", None)
                            and generator.config.voice_id or "?",
                "notes": f"Auto-queued after error: {issue.error}",
            })

    return issues, queue


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate Speechify TTS for planned repair issues.")
    p.add_argument("--plan", type=Path, required=True,
                   help="Path to repair_plan.json (input).")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Output directory (the audiobook_repairs/<chapter>/ root).")
    p.add_argument("--speechify-config", type=Path, default=None,
                   help="Path to Speechify config JSON. Falls back to ~/.speechify/config.json or SPEECHIFY_API_KEY env var.")
    p.add_argument("--offline", action="store_true",
                   help="Skip Speechify; just write the queue file.")
    p.add_argument("--best-of-n", type=int, default=4,
                   help="Draw up to N candidates per repair and keep the best by its "
                        "speech marks (completeness, no doubling). Default 4. Runs serially "
                        "and EARLY-STOPS on the first accepted take, so a clean first take "
                        "still costs one call; only issues that passed triage are generated. "
                        "Set 1 for single-shot.")
    p.add_argument("--best-of-retries", type=int, default=0,
                   help="Extra candidate draws beyond --best-of-n when none is accepted.")
    args = p.parse_args(argv)

    plan = read_json(args.plan)
    issues = [RepairIssue(**i) for i in plan.get("issues", [])]
    layout = OutputLayout(args.out_dir)
    layout.ensure()

    generator: Generator | None = None
    if not args.offline:
        cfg = load_config(args.speechify_config)
        if cfg is None:
            warn("No Speechify config found — going offline. A queue file will be written.")
        else:
            try:
                generator = SpeechifyGenerator(cfg)
            except RuntimeError as e:
                warn(f"Speechify init failed: {e}")
                generator = None

    issues, queue = generate_for_issues(
        issues, layout, generator,
        best_of_n=args.best_of_n, best_of_retries=args.best_of_retries,
    )

    # Update the plan in place
    plan["issues"] = [i.to_dict() for i in issues]
    plan["generation_step_completed_at"] = now_iso()
    write_json(args.plan, plan)

    if queue:
        queue_path = args.out_dir / "speechify_regen_queue.json"
        write_json(queue_path, {"created_at": now_iso(), "items": queue})
        info(f"Wrote {len(queue)} queue entries to {queue_path}")

    if generator and hasattr(generator, "close"):
        generator.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
