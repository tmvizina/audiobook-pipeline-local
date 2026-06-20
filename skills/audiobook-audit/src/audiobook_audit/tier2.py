"""Tier-2: the bounded, grounded, flag-gated investigative agent.

Runs ALONGSIDE deterministic tier-1 (never replacing it), only on the segments
tier-1 is least sure about. Reads cached features + the failure memory, fires at
most one probe, and emits flags that each CITE a measurable feature or an
``llm_cues`` match. It classifies/confidence-scores; it never decides
regeneration (that stays the untouched Stage-4 ``llm_judge.py``).

See docs/qa-agent/04-tier2-agent.md. The triage gate, grounding rule, and merge
are pure + testable; the LLM call is injectable (``runner=``) so tests never hit
a backend. ``f0/HNR/spectral_flatness`` live ONLY in the on-demand acoustic probe
(one span, behind this flag) — never in any tier-1 path.

This module does NOT import or touch ``llm_judge.py`` or the holistic reviewer.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from .models import Issue
from .failure_memory import FailureMemory, FailureType
from .normalize import normalize_for_compare

__all__ = [
    "Tier2Config", "extract_chunk_features", "should_investigate", "tail_truncation_suspect",
    "drift_sample", "enforce_grounding", "merge_tier2", "investigate", "run_tier2",
    "run_tier2_phase", "acoustic_probe", "MEMORY_TO_ISSUETYPE",
]

# The valid IssueType literals (models.py — keep in sync). A tier-2 flag's
# issue_type must be one of these; the LLM often echoes the memory_type_id instead,
# so we COERCE and RECORD the mismatch for the end-of-run report. A human promotes
# a recurring valid mismatch into models.IssueType + this set between runs.
_VALID_ISSUE_TYPES = {
    "missing_sentence", "missing_phrase", "missing_paragraph", "repeated_text",
    "mangled_sentence", "extra_text", "low_similarity", "timestamp_uncertain",
    "trailing_truncation",
}

# A failure-memory type_id -> the IssueType for the report (identity when the
# type_id is itself a valid IssueType, e.g. trailing_truncation). memory_type_id
# carries the real classification; this is just the report bucket.
MEMORY_TO_ISSUETYPE = {
    "missing_dialogue": "missing_sentence",
    "dropped_paragraph": "missing_paragraph",
    "garbled_word": "mangled_sentence",
    "trailing_truncation": "trailing_truncation",
    "spurious_noise": "extra_text",
}

# Default repair placement per failure-memory type, so a tier-2 flag carries a
# sensible repair_strategy_hint into auto_triage (replace_span can't double; insert
# is for genuinely-absent text). auto_triage still has final say + the judge vetoes.
MEMORY_TO_REPAIR_HINT = {
    "missing_dialogue": "insert",
    "dropped_paragraph": "insert",
    "garbled_word": "replace_span",
    "trailing_truncation": "replace_span",
    "spurious_noise": "replace_span",
}

# Confidence ceilings by grounding strength (docs/qa-agent/04 §grounding).
CAP_FEATURE = 0.95
CAP_LLM_CUE = 0.60
CAP_UNGROUNDED = 0.30


@dataclass
class Tier2Config:
    enabled: bool = False                 # the --tier2 flag; OFF by default
    backend: str = "auto"                 # auto | claude-cli | anthropic | off
    model: str = "sonnet"
    timeout: float = 120.0
    concurrency: int = 3                  # HARD CAP on simultaneous claude-cli calls
    max_tool_calls: int = 6               # HARD CAP per segment
    max_probes: int = 1                   # <= 1 probe per segment
    borderline_pass_lo: float = 0.78
    borderline_pass_hi: float = 0.85
    low_conf_threshold: float = 0.60
    # Trailing-truncation gate: the source's ENDING is not matched in the transcript
    # (audio cut before finishing). Below this token-set similarity of the source tail
    # vs the transcript -> suspect. NOT a trailing-silence gap (which fires on every
    # chunk's natural end-padding — the prior mis-calibration).
    tail_match_threshold: float = 0.70
    tail_words: int = 4                  # trailing source words that define "the ending"
                                         # (small enough that a SINGLE cut word still drops the score)
    drift_rate: float = 0.03
    drift_min: int = 3
    drift_max: int = 10
    investigate_fraction_cap: float = 0.25   # per-run budget: <= this share of chunks
    acoustic_probe: bool = False          # enable the f0/HNR/spectral_flatness probe


# ---------------------------------------------------------------------------
# Feature extraction (TOOL 2 — read already-computed evidence; no recompute)
# ---------------------------------------------------------------------------

def _seg_attr(transcript, name: str) -> List[float]:
    out: List[float] = []
    for s in getattr(transcript, "segments", None) or []:
        v = getattr(s, name, None)
        if isinstance(v, (int, float)):
            out.append(float(v))
    return out


def _last_whisper_word_end(transcript) -> Optional[float]:
    last = None
    for s in getattr(transcript, "segments", None) or []:
        for w in getattr(s, "words", None) or []:
            e = getattr(w, "end", None)
            if isinstance(e, (int, float)):
                last = float(e)
        if not (getattr(s, "words", None)):
            e = getattr(s, "end", None)
            if isinstance(e, (int, float)):
                last = float(e)
    return last


def _final_tail_similarity(source_text: Optional[str], transcript, *, tail_words: int) -> Optional[float]:
    """POSITION-AWARE similarity of the SOURCE's ending vs the TRANSCRIPT's ending:
    ``ratio`` of the last ``tail_words`` source words against the last ``tail_words``
    transcript words. ~1.0 when the audio ends where the source ends (complete);
    drops when the audio was cut before finishing (the transcript ends on EARLIER
    source words). Position-aware (unlike token-set), so it catches a cut final
    clause; robust to natural trailing silence (unlike a duration gap). None if
    there isn't enough text. Minor Whisper mishears at the very end may dip it — those
    just escalate to the agent (cheap) rather than auto-flagging."""
    src = normalize_for_compare(source_text or "").split()
    tx = normalize_for_compare(getattr(transcript, "text", "") or "").split()
    if len(src) < 3 or len(tx) < 2:
        return None
    k = min(tail_words, len(src), len(tx))
    src_tail = " ".join(src[-k:])
    tx_tail = " ".join(tx[-k:])
    return round(fuzz.ratio(src_tail, tx_tail) / 100.0, 3)


def extract_chunk_features(
    chunk_report, transcript=None, marks=None, duration_s: Optional[float] = None,
    *, source_text: Optional[str] = None, tail_words: int = 4,
) -> Dict[str, Any]:
    """The cached feature/timing vector for a chunk (TOOL 2). Reads the audit
    report + transcript + speechmarks already on disk — NO recompute, NO Whisper.
    Missing inputs simply omit their features (a signature must treat absence as
    'no evidence', never 'passes')."""
    f: Dict[str, Any] = {"chunk_id": getattr(chunk_report, "chunk_id", None)}
    f["overall_similarity"] = getattr(chunk_report, "overall_similarity", None)
    f["status"] = getattr(chunk_report, "status", None)

    dur = duration_s if duration_s is not None else getattr(chunk_report, "duration_seconds", None)
    if dur:
        f["duration_ms"] = round(float(dur) * 1000.0)

    # Whisper confidence aggregates (STORED-BUT-UNREAD by tier-1).
    logprobs = _seg_attr(transcript, "avg_logprob") if transcript is not None else []
    nsp = _seg_attr(transcript, "no_speech_prob") if transcript is not None else []
    if logprobs:
        f["avg_logprob_min"] = round(min(logprobs), 4)
    if nsp:
        f["no_speech_prob_max"] = round(max(nsp), 4)

    # Trailing-truncation PRIMARY signal: is the source's ending actually spoken?
    # (Robust to padding — the real "audio cut before finishing" tell.)
    tail_sim = _final_tail_similarity(source_text, transcript, tail_words=tail_words)
    if tail_sim is not None:
        f["final_tail_similarity"] = tail_sim

    # End-gap durations: INFORMATIONAL ONLY (a large gap is just natural trailing
    # silence, NOT truncation) — kept for the agent's context, not as a trigger.
    if transcript is not None:
        tdur = getattr(transcript, "duration", None)
        lw = _last_whisper_word_end(transcript)
        if isinstance(tdur, (int, float)) and lw is not None:
            f["transcript_end_gap_s"] = round(float(tdur) - lw, 3)
    if marks is not None and getattr(marks, "words", None) and dur:
        last_ms = max((w.end_ms for w in marks.words if getattr(w, "is_lexical", True)), default=None)
        if last_ms is not None:
            f["final_word_end_gap_ms"] = round(float(dur) * 1000.0 - last_ms)

    # Per-issue rollups already on the Issue objects.
    issues = list(getattr(chunk_report, "issues", None) or [])
    f["n_issues"] = len(issues)
    f["min_issue_confidence"] = min((i.confidence for i in issues), default=None)
    f["has_needs_human_review"] = any(getattr(i, "needs_human_review", False) for i in issues)
    f["has_unscored_span"] = any(
        getattr(i, "span_cleared", None) is None and getattr(i, "source_text", "")
        and getattr(i, "timestamp_confidence", "") not in ("speechmark_exact", "exact")
        for i in issues
    )
    f["input_presence_verdicts"] = sorted({
        i.input_presence_verdict for i in issues if getattr(i, "input_presence_verdict", None)
    })
    return f


# ---------------------------------------------------------------------------
# Triage gate (docs/qa-agent/04 §triage)
# ---------------------------------------------------------------------------

def should_investigate(chunk_report, cfg: Tier2Config) -> Tuple[bool, List[str]]:
    """Tier-2 looks at a chunk only if it is borderline. Returns (run?, reasons)."""
    reasons: List[str] = []
    issues = list(getattr(chunk_report, "issues", None) or [])
    if any(getattr(i, "needs_human_review", False) or i.confidence < cfg.low_conf_threshold
           for i in issues):
        reasons.append("low_confidence")
    sim = getattr(chunk_report, "overall_similarity", 1.0) or 0.0
    if getattr(chunk_report, "status", "") == "passed" and cfg.borderline_pass_lo <= sim < cfg.borderline_pass_hi:
        reasons.append("borderline_pass")
    if any(getattr(i, "span_cleared", None) is None and getattr(i, "source_text", "")
           and getattr(i, "timestamp_confidence", "") not in ("speechmark_exact", "exact")
           for i in issues):
        reasons.append("unscored_span")
    return (bool(reasons), reasons)


def tail_truncation_suspect(features: Dict[str, Any], cfg: Tier2Config) -> bool:
    """Deterministic pre-filter for the trailing-truncation blind spot (tier-1 has no
    detector). Escalates ONLY when the source's ENDING isn't matched in the transcript
    (``final_tail_similarity`` below the threshold) — i.e. the audio cut before
    finishing. This replaces the old trailing-GAP gate, which fired on every chunk's
    natural end-padding. Absence of the signal (no source text) is 'no evidence', never
    a trigger."""
    sim = features.get("final_tail_similarity")
    return isinstance(sim, (int, float)) and sim < cfg.tail_match_threshold


def drift_sample(chunk_ids: List[str], cfg: Tier2Config, *, salt: str = "") -> List[str]:
    """Deterministic random-ish sample of passed chunks for drift detection.

    No RNG — a stable sha1 hash per chunk_id, so the same input always yields the
    same sample (reproducible runs + tests). Sample size = ceil(rate*N) clamped to
    [drift_min, drift_max] (and <= N)."""
    if not chunk_ids:
        return []
    n = len(chunk_ids)
    k = max(cfg.drift_min, math.ceil(cfg.drift_rate * n))
    k = min(k, cfg.drift_max, n)
    scored = sorted(chunk_ids, key=lambda c: hashlib.sha1((salt + c).encode("utf-8")).hexdigest())
    return sorted(scored[:k])


# ---------------------------------------------------------------------------
# Grounding rule (anti-hallucination): every flag cites a real feature/cue
# ---------------------------------------------------------------------------

def enforce_grounding(flag: Dict[str, Any], features: Dict[str, Any],
                      memory_type: Optional[FailureType]) -> Dict[str, Any]:
    """Verify each flag's ``grounded_on`` against the ACTUAL feature vector + the
    type's ``llm_cues``, and cap confidence by grounding strength. A cited feature
    that is not present in ``features`` does not count (the agent can't invent
    evidence). Ungrounded flags are kept but capped low and routed to a human."""
    grounded_on = flag.get("grounded_on") or []
    cues = (memory_type.llm_cues if memory_type else [])
    has_feature = False
    has_cue = False
    verified: List[Dict[str, Any]] = []
    for g in grounded_on:
        kind = (g or {}).get("kind")
        name = (g or {}).get("name")
        if kind == "feature" and name in features and features.get(name) is not None:
            has_feature = True
            verified.append({"kind": "feature", "name": name, "value": features.get(name)})
        elif kind == "llm_cue" and (
            (isinstance(name, int) and 0 <= name < len(cues))
            or (isinstance(name, str) and any(name.strip() and name.strip() in c for c in cues))
        ):
            has_cue = True
            verified.append({"kind": "llm_cue", "name": name})
    if has_feature:
        cap = CAP_FEATURE
    elif has_cue:
        cap = CAP_LLM_CUE
    else:
        cap = CAP_UNGROUNDED
    conf = float(flag.get("confidence", 0.0) or 0.0)
    flag["confidence"] = round(min(conf, cap), 4)
    flag["grounded_on"] = verified
    flag["grounded"] = has_feature or has_cue
    # Ungrounded hunch -> human queue, never auto-regeneration.
    flag["route_to_human"] = (not (has_feature or has_cue)) or bool(flag.get("dissent"))
    return flag


# ---------------------------------------------------------------------------
# Merge (additive; NEVER lowers a tier-1 flag) (docs/qa-agent/04 §merge)
# ---------------------------------------------------------------------------

def _overlaps(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> bool:
    return a_hi >= b_lo and a_lo <= b_hi


def merge_tier2(tier1_issues: List[Issue], tier2_flags: List[Dict[str, Any]],
                *, chunk_id: str,
                type_report: Optional[List[Dict[str, Any]]] = None) -> List[Issue]:
    """Fold grounded tier-2 flags into the tier-1 issue list. Tier-2 may RAISE an
    overlapping tier-1 flag's confidence and tag it, or ADD a net-new flag, or
    DISSENT (mark a tier-1 flag as a suspected FP). It NEVER lowers or removes a
    tier-1 flag. Returns the (possibly longer) issue list."""
    out = list(tier1_issues)
    next_n = len(out) + 1
    for fl in tier2_flags:
        try:
            # span_ms tolerant of the LLM returning a null bound -> chunk-level (0,0),
            # keeping the flag rather than dropping it on a TypeError.
            span = fl.get("span_ms") or [0, 0]
            try:
                lo = float(span[0]) / 1000.0 if len(span) == 2 and span[0] is not None else 0.0
                hi = float(span[1]) / 1000.0 if len(span) == 2 and span[1] is not None else 0.0
            except (TypeError, ValueError):
                lo, hi = 0.0, 0.0
            target = None
            for iss in out:
                if _overlaps(lo, hi, iss.estimated_start_seconds, iss.estimated_end_seconds):
                    target = iss
                    break
            if fl.get("dissent") and target is not None:
                # Suspected false positive — preserve the tier-1 flag (never delete it),
                # but flip it OUT of the auto-repair lane and route it to a human. The
                # downstream auto_triage honors tier2_dissent and defers it.
                target.tier2_dissent = fl.get("rationale", "tier-2 suspects false positive")
                target.needs_repair = False
                target.needs_human_review = True
                continue
            if target is not None:
                # Raise (never lower) and tag with the memory type.
                target.confidence = max(target.confidence, float(fl.get("confidence", 0.0) or 0.0))
                target.memory_type_id = fl.get("memory_type_id")
                if target.source_tier is None:
                    target.notes = (target.notes + " [tier-2 corroborated]").strip()
                continue
            # Net-new flag. The LLM often echoes the memory_type_id into issue_type,
            # which may NOT be a valid IssueType literal. RECORD the mismatch (so the
            # end-of-run report can surface types worth promoting into models.IssueType)
            # and coerce to a valid bucket so the run never breaks.
            raw_itype = fl.get("issue_type")
            if raw_itype in _VALID_ISSUE_TYPES:
                itype = raw_itype
            else:
                if raw_itype and type_report is not None:
                    type_report.append({
                        "chunk_id": chunk_id, "reason": "unknown_issue_type",
                        "proposed_issue_type": raw_itype,
                        "memory_type_id": fl.get("memory_type_id"),
                    })
                itype = MEMORY_TO_ISSUETYPE.get(fl.get("memory_type_id", ""), "low_similarity")
            out.append(Issue(
                issue_id=f"{chunk_id}_t2_{next_n:03d}",
                type=itype,  # type: ignore[arg-type]
                severity="major" if fl.get("severity_suggestion") in ("major", "critical", "high") else "minor",
                confidence=float(fl.get("confidence", 0.0) or 0.0),
                needs_repair=False,                       # tier-2 never decides regeneration
                needs_human_review=bool(fl.get("route_to_human", True)),
                source_text=fl.get("source_text", ""),
                transcript_text=fl.get("transcript_text", ""),
                estimated_start_seconds=lo,
                estimated_end_seconds=hi,
                timestamp_confidence="approximate",
                recommended_action="manually_listen",
                repair_strategy_hint=MEMORY_TO_REPAIR_HINT.get(fl.get("memory_type_id", ""), ""),
                notes=fl.get("rationale", ""),
                source_tier="tier2",
                memory_type_id=fl.get("memory_type_id"),
            ))
            next_n += 1
        except Exception as e:  # noqa: BLE001 — a single malformed flag must not sink the merge
            if type_report is not None:
                type_report.append({
                    "chunk_id": chunk_id, "reason": "flag_error", "detail": str(e),
                    "memory_type_id": (fl or {}).get("memory_type_id"),
                    "proposed_issue_type": (fl or {}).get("issue_type"),
                })
            continue
    return out


# ---------------------------------------------------------------------------
# On-demand acoustic probe (TOOL 4 — TIER-2-ONLY; one span; graceful no-op)
# ---------------------------------------------------------------------------

def acoustic_probe(audio_path, start_ms: int, end_ms: int) -> Optional[Dict[str, float]]:
    """Compute f0-jitter / HNR / spectral-flatness on ONE span. The only
    TIER-2-ONLY new acoustic compute, gated behind --tier2 + --tier2-acoustic.
    Returns None gracefully if librosa/soundfile aren't installed or the span is
    bad — never raises, never required."""
    try:
        import librosa  # type: ignore
        import numpy as np  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    try:
        y, sr = librosa.load(str(audio_path), sr=None,
                             offset=max(0.0, start_ms / 1000.0),
                             duration=max(0.01, (end_ms - start_ms) / 1000.0))
        if y.size < sr // 50:
            return None
        flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr)
        f0 = f0[np.isfinite(f0)]
        jitter = float(np.mean(np.abs(np.diff(f0))) / (np.mean(f0) + 1e-9) * 100.0) if f0.size > 2 else 0.0
        return {"spectral_flatness": round(flat, 4), "f0_jitter_pct": round(jitter, 3)}
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# The agent call (TOOLS 1+2+3+(4) pre-gathered; ONE bounded LLM reasoning pass)
# ---------------------------------------------------------------------------

Runner = Callable[[str, str, Tier2Config], "Tuple[str, float]"]

_SYSTEM = (
    "You are TIER-2 of an audiobook QA detector. Tier-1 (deterministic) already ran; "
    "you investigate ONLY the borderline segment you are given. You are given its "
    "FEATURES (already measured) and the FAILURE MEMORY (known defect shapes, their "
    "signatures, llm_cues, and EXCLUSIONS). You cannot hear audio; reason only over "
    "the provided evidence.\n"
    "RULES:\n"
    "1. Every flag MUST cite grounded_on: either {\"kind\":\"feature\",\"name\":<a key that "
    "EXISTS in FEATURES>} or {\"kind\":\"llm_cue\",\"name\":<index into that type's llm_cues>}. "
    "Never invent a feature name.\n"
    "2. Do NOT flag anything matching a type's EXCLUSIONS (e.g. a respelling Whisper "
    "split into letters, a '#'/section-number heading, a function-word drop).\n"
    "3. You CLASSIFY and confidence-score. You never decide regeneration.\n"
    "4. If you suspect a tier-1 flag is a false positive, emit a flag with \"dissent\": true "
    "and a rationale — do not delete it. In particular, DISSENT on a tier-1 "
    "mangled_sentence whose content is present and only a PROPER NAME is heard "
    "differently (a respelling like 'dahsee'->'Darcy', or a name mishear) — that is a "
    "correct line Whisper transcribed loosely, not a defect to regenerate.\n"
    "Respond with ONLY JSON, no prose, no fence:\n"
    '{"flags":[{"memory_type_id":<id>,"issue_type":<nearest tier-1 IssueType or null>,'
    '"severity_suggestion":"major|minor","confidence":0.0,"span_ms":[start,end],'
    '"grounded_on":[{"kind":"feature","name":"..."}],"rationale":"one sentence",'
    '"dissent":false}]}'
)


def _build_user(segment_input: Dict[str, Any]) -> str:
    return json.dumps(segment_input, ensure_ascii=False, indent=2)


def _parse_flags(text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    blob = fenced.group(1) if fenced else None
    if blob is None:
        m = re.search(r"\{.*\}", text, re.S)
        blob = m.group(0) if m else None
    if not blob:
        return []
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return []
    flags = data.get("flags") if isinstance(data, dict) else None
    return [f for f in (flags or []) if isinstance(f, dict)]


def investigate(
    chunk_report, features: Dict[str, Any], memory: FailureMemory, cfg: Tier2Config,
    *, runner: Optional[Runner] = None, probe_result: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """One bounded LLM reasoning pass over pre-gathered evidence. Returns grounded,
    confidence-capped flags. Backend is injectable (tests pass ``runner``)."""
    detectable = memory.detectable()
    if probe_result:
        features = {**features, **probe_result}
    segment_input = {
        "chunk_id": getattr(chunk_report, "chunk_id", None),
        "tier1_issues": [
            {"issue_id": i.issue_id, "type": i.type, "confidence": i.confidence,
             "span_cleared": i.span_cleared, "input_presence_verdict": i.input_presence_verdict,
             "timestamp_confidence": i.timestamp_confidence, "source_text": i.source_text}
            for i in (getattr(chunk_report, "issues", None) or [])
        ],
        "features": features,
        "memory": [
            {"type_id": t.type_id, "severity": t.severity,
             "signatures": {k: v.model_dump() for k, v in t.signatures.items()},
             "llm_cues": t.llm_cues, "exclusions": t.exclusions}
            for t in detectable
        ],
    }
    user = _build_user(segment_input)
    try:
        text, _cost, _backend = _run(_SYSTEM, user, cfg, runner)
    except _Unavailable:
        return []
    type_by_id = {t.type_id: t for t in detectable}
    out: List[Dict[str, Any]] = []
    for fl in _parse_flags(text):
        mt = type_by_id.get(fl.get("memory_type_id"))
        out.append(enforce_grounding(fl, features, mt))
    return out


# --- backend (SEPARATE from llm_judge.py; never imports it) ----------------

class _Unavailable(Exception):
    pass


def _resolve_backend(cfg: Tier2Config) -> str:
    if cfg.backend != "auto":
        return cfg.backend
    if shutil.which("claude"):
        return "claude-cli"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "off"


def _kill_tree(pid: int) -> None:
    """Kill a claude -p process AND its child tree (claude spawns node helpers that
    can outlive the parent — left unchecked they accumulate and exhaust memory)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           capture_output=True, timeout=10)
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001 — best-effort cleanup, never raise
        pass


def _call_claude_cli(system: str, user: str, cfg: Tier2Config) -> Tuple[str, float]:
    exe = shutil.which("claude")
    if not exe:
        raise _Unavailable("`claude` CLI not on PATH")
    cmd = [exe, "-p", user, "--output-format", "json", "--model", cfg.model,
           "--system-prompt", system,
           "--disallowedTools", "Bash Edit Write Read Glob Grep WebSearch WebFetch Task NotebookEdit"]
    kw: Dict[str, Any] = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace")
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    with tempfile.TemporaryDirectory() as d:
        proc = subprocess.Popen(cmd, cwd=d, **kw)
        try:
            out, _err = proc.communicate(timeout=cfg.timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            raise _Unavailable("claude -p timed out")
        finally:
            # If it is somehow still alive, take down the whole tree so no
            # orphaned node helpers linger (the memory-accumulation failure mode).
            if proc.poll() is None:
                _kill_tree(proc.pid)
    out = (out or "").strip()
    if not out:
        raise _Unavailable(f"claude -p produced no output (rc={proc.returncode})")
    try:
        env = json.loads(out)
    except json.JSONDecodeError as e:
        raise _Unavailable(f"claude -p output not JSON: {e}") from e
    if env.get("is_error"):
        raise _Unavailable(f"claude -p error: {env.get('result') or env.get('subtype')}")
    return env.get("result", ""), float(env.get("total_cost_usd") or 0.0)


def _call_anthropic(system: str, user: str, cfg: Tier2Config) -> Tuple[str, float]:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise _Unavailable("ANTHROPIC_API_KEY not set")
    try:
        import anthropic  # type: ignore
    except ImportError as e:
        raise _Unavailable("anthropic SDK not installed") from e
    model = {"opus": "claude-opus-4-8", "sonnet": "claude-sonnet-4-6",
             "haiku": "claude-haiku-4-5"}.get(cfg.model, cfg.model)
    client = anthropic.Anthropic(api_key=key)
    resp = client.messages.create(model=model, max_tokens=1024,
                                  system=[{"type": "text", "text": system}],
                                  messages=[{"role": "user", "content": user}])
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text"), 0.0


def _run(system: str, user: str, cfg: Tier2Config, runner: Optional[Runner]) -> Tuple[str, float, str]:
    if runner is not None:
        text, cost = runner(system, user, cfg)
        return text, cost, "injected"
    backend = _resolve_backend(cfg)
    if backend == "off":
        raise _Unavailable("tier-2 backend unavailable (no claude CLI, no API key)")
    if backend == "claude-cli":
        text, cost = _call_claude_cli(system, user, cfg)
        return text, cost, "claude-cli"
    text, cost = _call_anthropic(system, user, cfg)
    return text, cost, "anthropic"


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_tier2(
    chunk_report, memory: FailureMemory, cfg: Tier2Config,
    *, transcript=None, marks=None, duration_s: Optional[float] = None,
    source_text: Optional[str] = None,
    runner: Optional[Runner] = None, audio_path=None, force: bool = False,
) -> Dict[str, Any]:
    """Investigate one chunk if the triage gate selects it; merge grounded flags
    into ``chunk_report.issues`` IN PLACE. Returns a small telemetry dict. No-op
    (and tier-1 untouched) when the gate doesn't fire and ``force`` is False."""
    run, reasons = should_investigate(chunk_report, cfg)
    features = extract_chunk_features(chunk_report, transcript, marks, duration_s,
                                      source_text=source_text, tail_words=cfg.tail_words)
    if tail_truncation_suspect(features, cfg):
        reasons = reasons + ["tail"]
        run = True
    if not (run or force):
        return {"investigated": False, "reasons": [], "n_flags": 0}
    probe_result = None
    if cfg.acoustic_probe and audio_path is not None and "tail" in reasons:
        # ONE probe per segment, on the chunk tail (the trailing-truncation suspect).
        dur_ms = features.get("duration_ms") or 0
        probe_result = acoustic_probe(audio_path, max(0, dur_ms - 1500), dur_ms)
    flags = investigate(chunk_report, features, memory, cfg,
                        runner=runner, probe_result=probe_result)
    chunk_report.issues = merge_tier2(list(getattr(chunk_report, "issues", None) or []),
                                      flags, chunk_id=getattr(chunk_report, "chunk_id", "chunk"))
    if chunk_report.issues and getattr(chunk_report, "status", "") == "passed":
        chunk_report.status = "flagged"
    return {"investigated": True, "reasons": reasons, "n_flags": len(flags),
            "probe": probe_result is not None}


def run_tier2_phase(
    items, memory: FailureMemory, cfg: Tier2Config,
    *, drift_set=None, runner: Optional[Runner] = None,
) -> Dict[str, Any]:
    """Investigate a whole chapter's triaged chunks with BOUNDED CONCURRENCY.

    ``items`` is an iterable of ``(chunk_report, transcript, marks, duration_s,
    audio_path, source_text)``. Triage is deterministic; only the gated chunks fire the agent,
    and at most ``cfg.concurrency`` claude calls run at once (the clamp that keeps
    memory bounded). Mutates each gated ``chunk_report.issues`` in place; returns
    telemetry. Each investigation failing is isolated — tier-1 stands."""
    drift_set = set(drift_set or ())
    selected = []  # (chunk_report, features, audio_path, reasons)
    for cr, tx, marks, dur, ap, src in items:
        if getattr(cr, "status", "") == "failed":
            continue
        feats = extract_chunk_features(cr, tx, marks, dur, source_text=src, tail_words=cfg.tail_words)
        run, reasons = should_investigate(cr, cfg)
        if tail_truncation_suspect(feats, cfg):
            reasons = reasons + ["tail"]
            run = True
        if getattr(cr, "chunk_id", None) in drift_set:
            run = True
            reasons = reasons + ["drift_sample"]
        if run:
            selected.append((cr, feats, ap, reasons))

    def _do(item):
        cr, feats, ap, reasons = item
        probe = None
        if cfg.acoustic_probe and ap is not None and "tail" in reasons:
            dm = feats.get("duration_ms") or 0
            probe = acoustic_probe(ap, max(0, dm - 1500), dm)
        return cr, investigate(cr, feats, memory, cfg, runner=runner, probe_result=probe)

    total_flags = 0
    type_report: List[Dict[str, Any]] = []   # mismatched/unknown issue_types this run
    workers = max(1, cfg.concurrency)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_do, it) for it in selected]
        for fut in as_completed(futs):
            try:
                cr, flags = fut.result()
            except Exception:  # noqa: BLE001 — one bad investigation never sinks the run
                continue
            # merge runs in THIS (main) thread, so type_report.append is single-threaded.
            cr.issues = merge_tier2(list(getattr(cr, "issues", None) or []), flags,
                                    chunk_id=getattr(cr, "chunk_id", "chunk"),
                                    type_report=type_report)
            if cr.issues and getattr(cr, "status", "") == "passed":
                cr.status = "flagged"
            total_flags += len(flags)
    return {"investigated": len(selected), "flags": total_flags, "concurrency": workers,
            "type_mismatches": type_report}
