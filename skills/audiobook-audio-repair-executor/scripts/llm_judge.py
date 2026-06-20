#!/usr/bin/env python3
"""LLM judge over Whisper evidence — the "did this repair actually land?" check.

Claude can't hear audio, so the judge reasons over the *transcript* evidence the
pipeline already produces (word-timestamped Whisper transcripts of the patched
region, plus the source text and the alignment deltas) and returns a structured
verdict: a clean fix, a doubled word, a doubled sentence, still-missing, etc.

Two hook points in the repair flow:
  * PRE-patch veto  — before regenerating, ask whether the flagged line is in
    fact already present (the function-word / mis-scored case). If present, skip
    the repair so we don't duplicate it.
  * POST-patch verdict — after Whisper re-transcribes the patched window, ask
    whether the patch is clean or introduced a stutter/duplication. A doubled_*
    verdict recommends rollback.

Backends (auto-selected; no API key required for the default):
  * claude-cli  — shells out to `claude -p ... --output-format json`, using the
    machine's Claude Code login (subscription tokens). DEFAULT.
  * anthropic   — the official SDK, only if ANTHROPIC_API_KEY is set.
  * off         — judging disabled.

Graceful degradation: if no backend can authenticate (e.g. `claude` isn't
logged in), the judge returns an "unavailable" verdict with needs_human_listen
rather than raising — the repair still lands, just unjudged.

Standalone:
    python llm_judge.py --mode post --evidence evidence.json [--model sonnet]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional

# Subscription-friendly default. The judgment is a short classification, so
# `sonnet` is a good quality/cost balance against a Claude Code subscription;
# override with --model opus for maximum care, or haiku to minimize token spend.
DEFAULT_MODEL = "sonnet"
DEFAULT_TIMEOUT = 120.0

PostVerdict = Literal[
    "clean_fix", "doubled_word", "doubled_sentence",
    "still_missing", "unrelated_change", "unsure", "unavailable",
]
PreVerdict = Literal["present", "absent", "unsure", "unavailable"]
Action = Literal["accept", "rollback", "redo_replace", "skip_repair", "human_listen"]

Backend = Literal["auto", "claude-cli", "anthropic", "off"]


@dataclass
class JudgeConfig:
    backend: Backend = "auto"
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    max_budget_usd: Optional[float] = None
    anthropic_key: Optional[str] = None  # explicit key; else env ANTHROPIC_API_KEY


@dataclass
class Verdict:
    verdict: str
    recommended_action: Action
    rationale: str = ""
    needs_human_listen: bool = False
    backend: str = ""
    cost_usd: float = 0.0
    raw: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "verdict": self.verdict,
            "recommended_action": self.recommended_action,
            "rationale": self.rationale,
            "needs_human_listen": self.needs_human_listen,
            "backend": self.backend,
            "cost_usd": self.cost_usd,
        }


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_POST_SYSTEM = (
    "You are a meticulous audiobook QA judge. You are given the SOURCE text a "
    "narrator should have read and a Whisper TRANSCRIPT of the audio AFTER an "
    "automated repair spliced in a regenerated clip. You cannot hear audio; "
    "judge only from the transcript evidence (it includes the words actually "
    "spoken, in order). Decide whether the repair is clean or introduced an "
    "artifact — most importantly a DOUBLED word or DOUBLED sentence (the same "
    "text read twice in a row), which is the failure mode to catch.\n"
    "Respond with ONLY a JSON object, no prose, no code fence:\n"
    '{"verdict": one of '
    '["clean_fix","doubled_word","doubled_sentence","still_missing","unrelated_change","unsure"], '
    '"rationale": "one short sentence"}'
)

_PRE_SYSTEM = (
    "You are a meticulous audiobook QA judge. An automated audit flagged a "
    "sentence as MISSING from the narration and is about to regenerate and "
    "splice it in. You are given the SOURCE sentence and a Whisper TRANSCRIPT "
    "of the existing audio around that spot. You cannot hear audio; judge only "
    "from the transcript. Whisper often drops short function words or "
    "re-segments, so a 'missing' line is frequently already present. Decide "
    "whether the source sentence's CONTENT is already present (so the repair "
    "should be SKIPPED to avoid duplicating it) or genuinely absent.\n"
    "Respond with ONLY a JSON object, no prose, no code fence:\n"
    '{"verdict": one of ["present","absent","unsure"], '
    '"rationale": "one short sentence"}'
)


def _fmt_evidence(evidence: Dict, *, pre: bool) -> str:
    src = (evidence.get("source_text") or "").strip()
    before = (evidence.get("context_before") or "").strip()
    after = (evidence.get("context_after") or "").strip()
    pre_tx = (evidence.get("pre_transcript") or "").strip()
    post_tx = (evidence.get("post_transcript") or "").strip()
    parts: List[str] = []
    parts.append("SOURCE SENTENCE:\n" + src)
    if before:
        parts.append("PRECEDING SOURCE LINE:\n" + before)
    if after:
        parts.append("FOLLOWING SOURCE LINE:\n" + after)
    if pre:
        parts.append("TRANSCRIPT OF EXISTING AUDIO AROUND THIS SPOT:\n" + (pre_tx or "(none)"))
        parts.append("Is the source sentence's content already present, or genuinely absent?")
    else:
        if pre_tx:
            parts.append("TRANSCRIPT BEFORE THE REPAIR (for reference):\n" + pre_tx)
        parts.append("TRANSCRIPT AFTER THE REPAIR (around the patch):\n" + (post_tx or "(none)"))
        rd = evidence.get("removed_duration")
        idur = evidence.get("inserted_duration")
        if rd is not None or idur is not None:
            parts.append(f"(repair removed {rd or 0:.2f}s and inserted {idur or 0:.2f}s of audio)")
        parts.append("Did the repair land cleanly, or is text doubled / still wrong?")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Verdict parsing
# ---------------------------------------------------------------------------

def parse_verdict_json(text: str) -> Optional[Dict]:
    """Pull the first JSON object out of the model's reply (tolerates a stray
    code fence or leading prose)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    blob = fenced.group(1) if fenced else None
    if blob is None:
        m = re.search(r"\{.*\}", text, re.S)
        blob = m.group(0) if m else None
    if not blob:
        return None
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None


_POST_ACTION = {
    "clean_fix": "accept",
    "doubled_word": "rollback",
    "doubled_sentence": "rollback",
    "still_missing": "redo_replace",
    "unrelated_change": "human_listen",
    "unsure": "human_listen",
}


def _verdict_from_post(data: Optional[Dict], backend: str, cost: float, raw: Dict) -> Verdict:
    v = (data or {}).get("verdict", "unsure")
    if v not in _POST_ACTION:
        v = "unsure"
    action = _POST_ACTION[v]
    return Verdict(
        verdict=v, recommended_action=action,  # type: ignore[arg-type]
        rationale=(data or {}).get("rationale", ""),
        needs_human_listen=action in ("rollback", "human_listen", "redo_replace"),
        backend=backend, cost_usd=cost, raw=raw,
    )


def _verdict_from_pre(data: Optional[Dict], backend: str, cost: float, raw: Dict) -> Verdict:
    v = (data or {}).get("verdict", "unsure")
    if v not in ("present", "absent", "unsure"):
        v = "unsure"
    action: Action = "skip_repair" if v == "present" else ("accept" if v == "absent" else "human_listen")
    return Verdict(
        verdict=v, recommended_action=action,
        rationale=(data or {}).get("rationale", ""),
        needs_human_listen=(v == "unsure"),
        backend=backend, cost_usd=cost, raw=raw,
    )


# ---------------------------------------------------------------------------
# Backends. Each returns (result_text, cost_usd) or raises JudgeUnavailable.
# ---------------------------------------------------------------------------

class JudgeUnavailable(Exception):
    pass


def _call_claude_cli(system: str, user: str, cfg: JudgeConfig) -> tuple[str, float]:
    exe = shutil.which("claude")
    if not exe:
        raise JudgeUnavailable("`claude` CLI not on PATH")
    cmd = [
        exe, "-p", user,
        "--output-format", "json",
        "--model", cfg.model,
        "--system-prompt", system,
        # A pure text classification needs no tools; deny them so the subprocess
        # can never touch the filesystem or run commands.
        "--disallowedTools",
        "Bash Edit Write Read Glob Grep WebSearch WebFetch Task NotebookEdit",
    ]
    if cfg.max_budget_usd is not None:
        cmd += ["--max-budget-usd", str(cfg.max_budget_usd)]
    # Run in an empty cwd so no CLAUDE.md is auto-discovered into the prompt.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        proc = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=cfg.timeout)
    out = proc.stdout.strip()
    if not out:
        raise JudgeUnavailable(f"claude -p produced no output (rc={proc.returncode}): {proc.stderr[:200]}")
    try:
        env = json.loads(out)
    except json.JSONDecodeError as e:
        raise JudgeUnavailable(f"claude -p output not JSON: {e}") from e
    result = env.get("result", "")
    if env.get("is_error"):
        # "Not logged in · Please run /login" lands here.
        raise JudgeUnavailable(f"claude -p error: {result or env.get('subtype')}")
    return result, float(env.get("total_cost_usd") or 0.0)


def _call_anthropic(system: str, user: str, cfg: JudgeConfig) -> tuple[str, float]:
    key = cfg.anthropic_key or os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise JudgeUnavailable("ANTHROPIC_API_KEY not set")
    try:
        import anthropic  # type: ignore
    except ImportError as e:
        raise JudgeUnavailable("anthropic SDK not installed") from e
    # Map bare aliases to full ids for the SDK.
    model = {
        "opus": "claude-opus-4-8", "sonnet": "claude-sonnet-4-6", "haiku": "claude-haiku-4-5",
    }.get(cfg.model, cfg.model)
    client = anthropic.Anthropic(api_key=key)
    resp = client.messages.create(
        model=model, max_tokens=512,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return text, 0.0


def _resolve_backend(cfg: JudgeConfig) -> Backend:
    if cfg.backend != "auto":
        return cfg.backend
    if shutil.which("claude"):
        return "claude-cli"
    if cfg.anthropic_key or os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "off"


# Injectable for tests: (system, user, cfg) -> (result_text, cost_usd)
Runner = Callable[[str, str, JudgeConfig], "tuple[str, float]"]


def _run(system: str, user: str, cfg: JudgeConfig, runner: Optional[Runner]) -> tuple[str, float, str]:
    if runner is not None:
        text, cost = runner(system, user, cfg)
        return text, cost, "injected"
    backend = _resolve_backend(cfg)
    if backend == "off":
        raise JudgeUnavailable("judging disabled (no claude CLI, no API key)")
    if backend == "claude-cli":
        text, cost = _call_claude_cli(system, user, cfg)
        return text, cost, "claude-cli"
    text, cost = _call_anthropic(system, user, cfg)
    return text, cost, "anthropic"


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def judge_postpatch(evidence: Dict, cfg: JudgeConfig, *, runner: Optional[Runner] = None) -> Verdict:
    user = _fmt_evidence(evidence, pre=False)
    try:
        text, cost, backend = _run(_POST_SYSTEM, user, cfg, runner)
    except JudgeUnavailable as e:
        return Verdict("unavailable", "human_listen", rationale=str(e), needs_human_listen=True, backend="off")
    return _verdict_from_post(parse_verdict_json(text), backend, cost, {"result": text})


def judge_prepatch(evidence: Dict, cfg: JudgeConfig, *, runner: Optional[Runner] = None) -> Verdict:
    user = _fmt_evidence(evidence, pre=True)
    try:
        text, cost, backend = _run(_PRE_SYSTEM, user, cfg, runner)
    except JudgeUnavailable as e:
        # Can't verify → don't veto; let the repair proceed but flag it.
        return Verdict("unavailable", "accept", rationale=str(e), needs_human_listen=True, backend="off")
    return _verdict_from_pre(parse_verdict_json(text), backend, cost, {"result": text})


# ---------------------------------------------------------------------------
# CLI (standalone / for wiring + manual testing)
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="LLM judge over Whisper evidence.")
    p.add_argument("--mode", choices=["pre", "post"], required=True)
    p.add_argument("--evidence", type=str, required=True,
                   help="Path to evidence JSON, or '-' to read stdin.")
    p.add_argument("--backend", default="auto", choices=["auto", "claude-cli", "anthropic", "off"])
    p.add_argument("--model", default=DEFAULT_MODEL, help="opus | sonnet | haiku | full id")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    p.add_argument("--max-budget-usd", type=float, default=None)
    args = p.parse_args(argv)

    raw = sys.stdin.read() if args.evidence == "-" else open(args.evidence, encoding="utf-8").read()
    evidence = json.loads(raw)
    cfg = JudgeConfig(backend=args.backend, model=args.model,
                      timeout=args.timeout, max_budget_usd=args.max_budget_usd)
    v = (judge_prepatch if args.mode == "pre" else judge_postpatch)(evidence, cfg)
    print(json.dumps(v.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
