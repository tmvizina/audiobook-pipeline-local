"""Minimal Speechify client. Lifted from speechify_batch_tts.py so this skill
is self-contained — no dependency on a file in /Desktop/.

Only the bits the batch pipeline needs: per-chunk MP3 generation with retry and
backoff, manifest write-through.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx


# ---------------------------------------------------------------------------
# Response unwrapping
# ---------------------------------------------------------------------------

def _extract_audio_and_marks(body: bytes):
    """Unwrap a Speechify /v1/audio/speech response.

    Speechify returns JSON: {"audio_data": "<base64-encoded WAV>",
    "speech_marks": {...per-word timings...}, "billable_characters_count": N}.
    Despite the Accept: audio/mpeg header, raw MP3 is not what comes back from
    this endpoint. Returns a 3-tuple ``(audio_bytes, speech_marks, billable)``:
    ``speech_marks``/``billable`` are None when the response is raw audio or the
    fields are absent. If the response looks like raw audio already (RIFF / ID3 /
    MPEG frame sync), pass it through unchanged for forward compatibility with
    other endpoints."""
    if not body:
        return body, None, None
    # Raw-audio fast paths
    if body[:4] == b"RIFF" or body[:3] == b"ID3":
        return body, None, None
    if len(body) >= 2 and body[0] == 0xFF and (body[1] & 0xE0) == 0xE0:
        return body, None, None
    # JSON envelope
    if body[:1] in (b"{", b"["):
        try:
            envelope = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return body, None, None
        if not isinstance(envelope, dict):
            return body, None, None
        b64 = (
            envelope.get("audio_data")
            or envelope.get("audioData")
            or envelope.get("audio")
        )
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
        billable = (
            envelope.get("billable_characters_count")
            or envelope.get("billable_characters")
        )
        return audio, marks, billable
    return body, None, None


def _extract_audio_bytes(body: bytes) -> bytes:
    """Backward-compatible wrapper: return only the audio bytes."""
    audio, _marks, _billable = _extract_audio_and_marks(body)
    return audio


DEFAULT_URL = "https://api.speechify.ai/v1/audio/speech"
DEFAULT_VOICE = "john-rhys-davies"
DEFAULT_MODEL = "simba-english"
DEFAULT_LANGUAGE = "en-US"
DEFAULT_TIMEOUT = 180.0
DEFAULT_RETRIES = 10
DEFAULT_REQUEST_DELAY = 15.0


# ---------------------------------------------------------------------------
# Token + config resolution
# ---------------------------------------------------------------------------

def resolve_token(cli_token: Optional[str], speechify_config: Optional[Path]) -> str:
    """Priority: --token > SPEECHIFY_API_KEY env var > speechify_config.api_key."""
    token = (cli_token or "").strip() or os.environ.get("SPEECHIFY_API_KEY", "").strip()
    if not token and speechify_config and speechify_config.exists():
        cfg = json.loads(speechify_config.read_text(encoding="utf-8"))
        token = (cfg.get("api_key") or "").strip()
    if not token:
        raise SystemExit(
            "Speechify token not found. Set $SPEECHIFY_API_KEY, pass --token, "
            "or add 'api_key' to speechify_config.json."
        )
    return token


def load_config(speechify_config: Optional[Path]) -> dict:
    """Read speechify_config.json if present; return defaults otherwise."""
    if not speechify_config or not speechify_config.exists():
        return {}
    return json.loads(speechify_config.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------

def _backoff_5xx(attempt: int) -> float:
    """Exponential backoff with jitter, capped at 60s. For 5xx/network errors."""
    return min(60.0, 2.0 ** attempt) * (0.5 + random.random() * 0.5)


def _backoff_429(attempt: int) -> float:
    """Exponential backoff with jitter, capped at 900s (15 min). For HTTP 429."""
    return min(900.0, 2.0 ** attempt) * (0.5 + random.random() * 0.5)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class SpeechifyClient:
    def __init__(
        self,
        token: str,
        *,
        url: str = DEFAULT_URL,
        voice_id: str = DEFAULT_VOICE,
        model: str = DEFAULT_MODEL,
        language: Optional[str] = DEFAULT_LANGUAGE,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
        request_delay: float = DEFAULT_REQUEST_DELAY,
        audio_format: Optional[str] = None,
        loudness_normalization: Optional[bool] = None,
        text_normalization: Optional[bool] = None,
    ) -> None:
        self.url = url
        self.voice_id = voice_id
        self.model = model
        self.language = language
        # Optional Speechify request knobs — only sent when explicitly set, so
        # the default request is byte-identical to before (back-compatible).
        self.audio_format = audio_format                      # mp3 | ogg | aac | wav (API default: wav)
        self.loudness_normalization = loudness_normalization  # Speechify's own -14 LUFS norm
        self.text_normalization = text_normalization          # numbers/dates -> words
        self.retries = retries
        self.request_delay = max(0.0, request_delay)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=30.0),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _synthesize_raw(self, text: str):
        """POST once with retry/backoff; return (audio_bytes, speech_marks, billable)."""
        payload: dict = {"input": text, "voice_id": self.voice_id, "model": self.model}
        if self.language:
            payload["language"] = self.language
        if self.audio_format:
            payload["audio_format"] = self.audio_format
        # loudness/text normalization live under the request's `options` object.
        opts: dict = {}
        if self.loudness_normalization is not None:
            opts["loudness_normalization"] = self.loudness_normalization
        if self.text_normalization is not None:
            opts["text_normalization"] = self.text_normalization
        if opts:
            payload["options"] = opts

        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = await self._client.post(self.url, json=payload)
                if resp.status_code == 200:
                    if not resp.content:
                        raise RuntimeError("Empty response body from Speechify")
                    if self.request_delay > 0:
                        await asyncio.sleep(self.request_delay)
                    return _extract_audio_and_marks(resp.content)
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt >= self.retries:
                        snippet = resp.text[:300] if hasattr(resp, "text") else ""
                        raise RuntimeError(
                            f"Speechify HTTP {resp.status_code} after {attempt + 1} attempts: {snippet}"
                        )
                    delay = _backoff_429(attempt) if resp.status_code == 429 else _backoff_5xx(attempt)
                    await asyncio.sleep(delay)
                    continue
                snippet = resp.text[:300] if hasattr(resp, "text") else ""
                raise RuntimeError(f"Speechify HTTP {resp.status_code}: {snippet}")
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                last_exc = e
                if attempt < self.retries:
                    await asyncio.sleep(_backoff_5xx(attempt))
                    continue
                break
        raise last_exc if last_exc else RuntimeError("Unknown synthesis failure")

    async def synthesize(self, text: str) -> bytes:
        """Return only the audio bytes (backward-compatible)."""
        audio, _marks, _billable = await self._synthesize_raw(text)
        return audio

    async def synthesize_with_marks(self, text: str):
        """Return (audio_bytes, speech_marks, billable_characters)."""
        return await self._synthesize_raw(text)


# ---------------------------------------------------------------------------
# Per-chunk generation with manifest write-through
# ---------------------------------------------------------------------------

async def generate_chunk(
    chunk: dict,
    *,
    client: SpeechifyClient,
    audio_out_dir: Path,
    overwrite: bool = False,
    dry_run: bool = False,
) -> str:
    """Generate one chunk's MP3 and update its speechify block in place.

    Returns one of: 'generated', 'skipped_existing', 'skipped_empty', 'failed', 'dry_run'.
    """
    chunk_id = chunk.get("chunk_id") or "?"
    text = (chunk.get("text") or "").strip()
    out_path = audio_out_dir / f"{chunk_id}.mp3"
    speechify = chunk.setdefault("speechify", {})

    if not text:
        speechify["status"] = "skipped"
        return "skipped_empty"

    if out_path.exists() and not overwrite:
        speechify["status"] = "generated"
        speechify["audio_file"] = str(out_path.resolve())
        speechify["voice_id"] = client.voice_id
        speechify["model"] = client.model
        speechify["audio_format"] = "mp3"
        speechify["billable_characters"] = len(text)
        if not speechify.get("completed_at"):
            mtime = datetime.fromtimestamp(out_path.stat().st_mtime, tz=timezone.utc)
            speechify["completed_at"] = mtime.isoformat(timespec="seconds")
        return "skipped_existing"

    if dry_run:
        return "dry_run"

    try:
        audio, speech_marks, billable = await client.synthesize_with_marks(text)
    except Exception as e:
        speechify["status"] = "generation_failed"
        speechify.setdefault("generation_attempts", []).append({
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": "speechify",
            "success": False,
            "error": f"{type(e).__name__}: {e}",
        })
        return "failed"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".mp3.part")
    tmp.write_bytes(audio)
    tmp.replace(out_path)

    # Persist Speechify's per-word speech marks (authoritative word timings)
    # next to the audio so downstream sync/splice tools can use them.
    marks_path = None
    if speech_marks is not None:
        marks_path = out_path.with_suffix(".speechmarks.json")
        marks_tmp = marks_path.parent / (marks_path.name + ".part")
        marks_tmp.write_text(json.dumps(speech_marks, ensure_ascii=False), encoding="utf-8")
        marks_tmp.replace(marks_path)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    speechify.update({
        "status": "generated",
        "audio_file": str(out_path.resolve()),
        "voice_id": client.voice_id,
        "model": client.model,
        "audio_format": "mp3",
        "completed_at": now,
        "billable_characters": billable if billable is not None else len(text),
        "speech_marks_file": str(marks_path.resolve()) if marks_path else None,
    })
    speechify.setdefault("generation_attempts", []).append({
        "recorded_at": now,
        "provider": "speechify",
        "success": True,
        "audio_file": str(out_path.resolve()),
    })
    return "generated"
