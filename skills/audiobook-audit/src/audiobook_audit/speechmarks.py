"""Speechmark ingestion — Strategy 6 (speechmark-anchored localization).

Reads Speechify's on-disk ``<chunk>.speechmarks.json`` — the engine's own
per-word timing + text metadata for what it synthesized — and exposes a small,
pure, deterministic API the audit can layer on top of Whisper:

  * ``load_speechmarks(path)``              -> SpeechMarks | None  (coverage probe)
  * ``SpeechMarks.locate(unit_text)``       -> Span | None         (EXACT ms span)
  * ``SpeechMarks.present_in_value(text)``  -> bool                (engine-input presence)
  * ``SpeechMarks.adjacent_identical_tokens()`` -> list            (advisory anomaly)
  * ``SpeechMarks.near_zero_duration_words(...)`` -> list          (advisory anomaly)

HONESTY (see ``strategy-6-speechmark-anchored-alignment.md``):
  - Speechmarks are GENERATION METADATA, not a re-listen. A located span is the
    deterministic *address* of a unit in the produced audio; it is never proof
    the audio is acoustically correct (that stays Whisper's job).
  - Localization is exact only to the engine's WORD-OBJECT granularity. Short
    lines can be merged into one word object (e.g. ``'"fist," he said.\\n\\n'``);
    a unit whose start/end falls *inside* a merged object has no independent
    boundary, so ``locate()`` returns ``None`` and the caller must fall back to
    Whisper-neighbor estimation.
  - ``value`` carries TTS respellings tokenized across multiple word objects
    (e.g. ``'van','-','THAM','-','puhr'`` for "vampire") and engine-mutated
    punctuation. v1 matching is plain-normalized; respelled names will NOT match
    and fall back. A reverse-map normalization adapter is future work (TODO:
    route through ``normalize.compile_reverse_pronunciation``).
  - Char offsets are NON-MONOTONIC under doubled tokens (two word objects can
    share a char offset while time advances); we key on time only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

__all__ = [
    "SpeechMarkWord",
    "SpeechMarks",
    "Span",
    "load_speechmarks",
    "speechmark_path_for_audio",
    "annotate_issues",
]

# A located audio span, in seconds, plus the granularity that produced it.
Span = Tuple[float, float, str]  # (start_seconds, end_seconds, granularity)

_TOKEN_STRIP = re.compile(r"[^a-z0-9']+")


def _norm_token(raw: str) -> str:
    """Normalize one whitespace-delimited token for matching.

    Lowercase, drop everything but ``[a-z0-9']`` (so ``"Shield."`` -> ``shield``,
    ``"MORT-lok"`` -> ``mortlok``). Returns ``""`` for punctuation/markup-only
    tokens (``"\\n"``, ``'"'``, ``"—"``)."""
    return _TOKEN_STRIP.sub("", raw.lower())


def _tokens(text: str) -> List[str]:
    """Whitespace-split then normalize, dropping empties (punctuation/markup)."""
    return [t for t in (_norm_token(p) for p in text.split()) if t]


def speechmark_path_for_audio(audio_file: Path) -> Path:
    """``ch07_0002.mp3`` -> ``ch07_0002.speechmarks.json`` (sibling)."""
    return Path(audio_file).with_suffix(".speechmarks.json")


@dataclass(frozen=True)
class SpeechMarkWord:
    """One word object from the speechmark file. ``*_ms`` are the audio bounds."""
    value: str
    start_char: int
    end_char: int
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def is_lexical(self) -> bool:
        """True if the token carries at least one alphanumeric (vs pure
        punctuation/markup such as ``'"'`` or ``'\\n'``). Non-lexical tokens are
        excluded from localization and from the near-zero-duration anomaly so a
        legitimately-short ``'"'`` (~42 ms) is never flagged."""
        return bool(_norm_token(self.value))


# One flattened, normalized lexical sub-token, carrying its word-object identity
# and whether it sits at the start/end of that object (so locate() can require
# the matched run to align to real word-object edges).
@dataclass(frozen=True)
class _FlatToken:
    norm: str
    word_index: int
    is_obj_start: bool
    is_obj_end: bool
    start_ms: int
    end_ms: int


@dataclass
class SpeechMarks:
    """Parsed speechmark file for one audio chunk."""
    value: str
    words: List[SpeechMarkWord]
    start_ms: int = 0
    end_ms: int = 0

    # --- construction -----------------------------------------------------
    @classmethod
    def from_obj(cls, obj) -> Optional["SpeechMarks"]:
        """Build from the parsed JSON (a single ``sentence`` dict, or a list of
        them). Returns ``None`` if the structure is unrecognizable — the caller
        then uses the coverage-fallback path."""
        sentences = obj if isinstance(obj, list) else [obj]
        words: List[SpeechMarkWord] = []
        value_parts: List[str] = []
        start_ms: Optional[int] = None
        end_ms = 0
        saw_sentence = False
        for s in sentences:
            if not isinstance(s, dict):
                continue
            saw_sentence = True
            if isinstance(s.get("value"), str):
                value_parts.append(s["value"])
            for w in s.get("chunks") or []:
                if not isinstance(w, dict) or w.get("type") not in (None, "word"):
                    continue
                try:
                    sm = int(w.get("start_time", 0))
                    em = int(w.get("end_time", 0))
                except (TypeError, ValueError):
                    continue
                words.append(
                    SpeechMarkWord(
                        value=str(w.get("value", "")),
                        start_char=int(w.get("start", 0) or 0),
                        end_char=int(w.get("end", 0) or 0),
                        start_ms=sm,
                        end_ms=em,
                    )
                )
                start_ms = sm if start_ms is None else min(start_ms, sm)
                end_ms = max(end_ms, em)
        if not saw_sentence or not words:
            return None
        return cls(
            value="".join(value_parts),
            words=words,
            start_ms=start_ms or 0,
            end_ms=end_ms,
        )

    # --- internal: flattened lexical token stream -------------------------
    def _flat(self) -> List[_FlatToken]:
        flat: List[_FlatToken] = []
        for wi, w in enumerate(self.words):
            if not w.is_lexical:
                continue
            toks = _tokens(w.value)
            for k, t in enumerate(toks):
                flat.append(
                    _FlatToken(
                        norm=t,
                        word_index=wi,
                        is_obj_start=(k == 0),
                        is_obj_end=(k == len(toks) - 1),
                        start_ms=w.start_ms,
                        end_ms=w.end_ms,
                    )
                )
        return flat

    # --- localization (EXACT, word-object-boundary-aligned) ---------------
    def locate(self, unit_text: str, *, from_ms: Optional[int] = None) -> Optional[Span]:
        """Return the deterministic ``(start_s, end_s, granularity)`` span of
        ``unit_text`` in the produced audio, or ``None`` if it cannot be located
        to a clean word-object boundary.

        Matching is plain-normalized and requires a contiguous token run whose
        first token is the START of its word object and whose last token is the
        END of its word object — so a unit that begins or ends *inside* a merged
        word object (the short-line case) returns ``None`` rather than reporting
        the whole blob's bounds. ``from_ms`` optionally disambiguates a repeated
        phrase by preferring the first match at/after that time.
        """
        ut = _tokens(unit_text)
        if not ut:
            return None
        flat = self._flat()
        n = len(ut)
        best: Optional[Span] = None
        for i in range(0, len(flat) - n + 1):
            if flat[i].norm != ut[0]:
                continue
            run = flat[i : i + n]
            if [f.norm for f in run] != ut:
                continue
            if not (run[0].is_obj_start and run[-1].is_obj_end):
                # Boundary falls inside a merged word object — no independent
                # address. Honest fallback.
                continue
            span: Span = (run[0].start_ms / 1000.0, run[-1].end_ms / 1000.0, "engine_word_object")
            if from_ms is None:
                return span
            if run[0].start_ms >= from_ms:
                return span
            best = best or span  # remember an earlier-than-hint match as a fallback
        return best

    # --- engine-input presence (lenient; tolerates merges) ----------------
    def present_in_value(self, unit_text: str, *, normalize=None) -> bool:
        """Was ``unit_text`` part of what the engine actually rendered?

        Lenient on purpose (the ``present_in_value`` boolean of the S6 cross-tab):
        checks for a contiguous run of the unit's normalized tokens, so a unit
        MERGED into one word object still reads present (unlike ``locate``, which
        needs a clean boundary).

        ``normalize`` (S6 value-adapter): an optional ``callable(text) -> str`` —
        in practice the reverse-pronunciation map. When given, BOTH the unit and
        the *contiguous* ``value`` string are run through it before tokenizing, so
        a TTS respelling tokenized across word objects (``'van','THAM','puhr'`` for
        "vampire", ``'DAH','si'`` for "Dossi") still matches the natural source
        spelling. Operating on the contiguous ``value`` string (not the per-word
        stream) is what lets the reverse map see the respelling intact before
        tokenization splits it. Without ``normalize``, matching is plain over the
        per-word stream and respelled names will read absent (a ``prep_drop``
        *candidate* to confirm against the manifest).
        """
        if normalize is not None:
            ut = _tokens(normalize(unit_text))
            stream = _tokens(normalize(self.value))
        else:
            ut = _tokens(unit_text)
            stream = [f.norm for f in self._flat()]
        if not ut:
            return False
        n = len(ut)
        for i in range(0, len(stream) - n + 1):
            if stream[i : i + n] == ut:
                return True
        return False

    # --- localization-determinism sizing (S6 open question 4) -------------
    def classify_units(self, unit_texts, *, normalize=None) -> dict:
        """Classify each source unit against this chunk's marks:

          * ``locatable`` — ``locate`` returns an exact word-object span (the
            ``speechmark_exact`` win),
          * ``merged``    — ``present_in_value`` but NOT locatable (the unit lives
            inside a merged word object → no independent boundary, S6 Risk 7),
          * ``absent``    — not present in the engine input (a ``prep_drop``
            candidate).

        Returns the counts plus ``determinism_ratio`` = locatable / total. Sizes
        the headline localization win against the merged-short-line degradation —
        i.e. answers "what fraction of flags get an exact address?" on real data.
        """
        loc = merged = absent = 0
        for t in unit_texts:
            if self.locate(t) is not None:
                loc += 1
            elif self.present_in_value(t, normalize=normalize):
                merged += 1
            else:
                absent += 1
        total = len(unit_texts) if hasattr(unit_texts, "__len__") else (loc + merged + absent)
        return {
            "locatable": loc,
            "merged": merged,
            "absent": absent,
            "total": total,
            "determinism_ratio": (loc / total) if total else 0.0,
        }

    # --- advisory structural anomalies (Change C, advisory-only) ----------
    def adjacent_identical_tokens(self) -> List[Tuple[str, int, int]]:
        """Consecutive lexical word objects with the same normalized value.

        Returns ``(value, first_start_ms, second_end_ms)`` tuples. NOTE: this is
        NOT a stutter fingerprint — a faithfully-synthesized source-text doubling
        looks identical; resolution requires the manifest/source comparison.
        """
        out: List[Tuple[str, int, int]] = []
        lex = [w for w in self.words if w.is_lexical]
        for a, b in zip(lex, lex[1:]):
            if _norm_token(a.value) and _norm_token(a.value) == _norm_token(b.value):
                out.append((a.value, a.start_ms, b.end_ms))
        return out

    def near_zero_duration_words(self, *, threshold_ms: int = 60) -> List[SpeechMarkWord]:
        """Lexical words shorter than ``threshold_ms`` (clip/dropout suspects).

        Excludes non-lexical tokens, so a legitimately short ``'"'`` (~42 ms) is
        never flagged. Advisory-only until calibrated.
        """
        return [w for w in self.words if w.is_lexical and w.duration_ms < threshold_ms]


def load_speechmarks(path: Path) -> Optional[SpeechMarks]:
    """Load a ``*.speechmarks.json``. Returns ``None`` if the file is absent or
    unparseable (coverage-fallback path) — never raises on a bad file."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        return SpeechMarks.from_obj(obj)
    except Exception:  # noqa: BLE001 — defensive: a malformed file must fall back, not crash the audit
        return None


_MISSING_TYPES = {"missing_sentence", "missing_phrase", "missing_paragraph"}
_PRESENCE_TYPES = _MISSING_TYPES | {"mangled_sentence"}


def annotate_issues(issues, marks: Optional[SpeechMarks], *, normalize=None):
    """Layer speechmark evidence onto already-detected issues, in place.

    Duck-typed on the Issue model (no import) so this stays a leaf module. For
    each issue with a ``source_text``:
      * if the unit localizes to a clean word-object span, override
        ``estimated_start/end_seconds`` with the EXACT bounds and set
        ``timestamp_confidence='speechmark_exact'`` / ``anchor_source='speechmark'``;
        otherwise tag ``anchor_source='whisper_neighbor'`` (the estimate is kept).
      * for missing*/mangled issues, fill the engine-input presence cross-tab
        (``present_in_value`` / ``present_in_whisper`` / ``input_presence_verdict``).

    These are CANDIDATES, not determinations (see strategy-6): ``present_in_whisper``
    is derived from the audit's own missing-vs-mangled classification (not a fresh
    transcription), and ``present_in_value`` can read False for a respelled name
    (unless the reverse-map `normalize` callable is passed), so a ``prep_drop`` must be confirmed
    against the manifest chunk text and a ``synth_drop`` against the audio. Returns
    ``issues`` (mutated). No-op when ``marks is None`` (coverage fallback).
    """
    if marks is None:
        return issues
    for iss in issues:
        src = getattr(iss, "source_text", "") or ""
        if src:
            span = marks.locate(src)
            if span is not None:
                iss.estimated_start_seconds = span[0]
                iss.estimated_end_seconds = span[1]
                iss.timestamp_confidence = "speechmark_exact"
                iss.anchor_source = "speechmark"
            elif getattr(iss, "anchor_source", None) is None:
                iss.anchor_source = "whisper_neighbor"
        if getattr(iss, "type", None) in _PRESENCE_TYPES and src:
            present_value = marks.present_in_value(src, normalize=normalize)
            present_whisper = iss.type == "mangled_sentence"
            iss.present_in_value = present_value
            iss.present_in_whisper = present_whisper
            if not present_value:
                iss.input_presence_verdict = "prep_drop"
            elif not present_whisper:
                iss.input_presence_verdict = "synth_drop"
            else:
                iss.input_presence_verdict = "present_in_both"
    return issues
