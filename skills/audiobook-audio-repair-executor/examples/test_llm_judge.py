#!/usr/bin/env python3
"""Unit tests for llm_judge — proves the no-API-key plumbing without a login.

Covers verdict parsing (incl. code fences / stray prose), action mapping,
graceful degradation when no backend is authenticated, and the exact Claude Code
`--output-format json` envelope handling (is_error path = the real "Not logged in"
shape). The live model judgment is verified separately on a logged-in machine.

Run:  python3 examples/test_llm_judge.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import llm_judge as J  # noqa: E402

_fail = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _fail
    if not cond:
        _fail += 1
    print(f"  [{'ok  ' if cond else 'FAIL'}] {label}" + (f"  — {detail}" if detail and not cond else ""))


CFG = J.JudgeConfig()

POST_EVID = {
    "source_text": "The road had not forgiven them.",
    "context_before": "They walked on.",
    "post_transcript": "they walked on the road had not forgiven them the road had not forgiven them",
    "removed_duration": 0.0, "inserted_duration": 3.1,
}
PRE_EVID = {
    "source_text": "The road had not forgiven them.",
    "pre_transcript": "they walked on the road had not forgiven them and night fell",
}


def runner_returning(text):
    def _r(system, user, cfg):
        return text, 0.0
    return _r


def runner_raising(_msg="boom"):
    def _r(system, user, cfg):
        raise J.JudgeUnavailable(_msg)
    return _r


# ---------------------------------------------------------------------------
print("parse_verdict_json:")
check("plain JSON", J.parse_verdict_json('{"verdict":"clean_fix"}') == {"verdict": "clean_fix"})
check("fenced JSON", J.parse_verdict_json('```json\n{"verdict":"doubled_word"}\n```') == {"verdict": "doubled_word"})
check("prose then JSON", (J.parse_verdict_json('Here is my answer: {"verdict":"unsure","rationale":"x"}') or {}).get("verdict") == "unsure")
check("garbage -> None", J.parse_verdict_json("no json here") is None)

print("\npost-patch verdicts (injected runner):")
v = J.judge_postpatch(POST_EVID, CFG, runner=runner_returning('{"verdict":"doubled_sentence","rationale":"line read twice"}'))
check("doubled_sentence -> rollback + needs_listen", v.verdict == "doubled_sentence" and v.recommended_action == "rollback" and v.needs_human_listen)
v = J.judge_postpatch(POST_EVID, CFG, runner=runner_returning('{"verdict":"clean_fix"}'))
check("clean_fix -> accept, no listen", v.verdict == "clean_fix" and v.recommended_action == "accept" and not v.needs_human_listen)
v = J.judge_postpatch(POST_EVID, CFG, runner=runner_returning('{"verdict":"still_missing"}'))
check("still_missing -> redo_replace", v.recommended_action == "redo_replace")
v = J.judge_postpatch(POST_EVID, CFG, runner=runner_returning('{"verdict":"banana"}'))
check("unknown verdict -> unsure/human_listen", v.verdict == "unsure" and v.recommended_action == "human_listen")
v = J.judge_postpatch(POST_EVID, CFG, runner=runner_raising("Not logged in"))
check("backend unavailable -> unavailable + human_listen (repair still lands)", v.verdict == "unavailable" and v.needs_human_listen)

print("\npre-patch veto (injected runner):")
v = J.judge_prepatch(PRE_EVID, CFG, runner=runner_returning('{"verdict":"present","rationale":"already there"}'))
check("present -> skip_repair", v.verdict == "present" and v.recommended_action == "skip_repair")
v = J.judge_prepatch(PRE_EVID, CFG, runner=runner_returning('{"verdict":"absent"}'))
check("absent -> accept (proceed)", v.recommended_action == "accept")
v = J.judge_prepatch(PRE_EVID, CFG, runner=runner_raising())
check("unavailable -> accept (do NOT veto on failure)", v.verdict == "unavailable" and v.recommended_action == "accept")

print("\nClaude Code CLI envelope handling (monkeypatched subprocess):")
_orig_which, _orig_run = J.shutil.which, J.subprocess.run


def _fake_run_success(cmd, **kw):
    env = ('{"type":"result","subtype":"success","is_error":false,"duration_ms":900,'
           '"result":"{\\"verdict\\": \\"doubled_sentence\\", \\"rationale\\": \\"twice\\"}",'
           '"session_id":"x","total_cost_usd":0.0012,"usage":{}}')
    return subprocess.CompletedProcess(cmd, 0, stdout=env, stderr="")


def _fake_run_not_logged_in(cmd, **kw):
    env = ('{"type":"result","subtype":"success","is_error":true,"duration_ms":46,'
           '"result":"Not logged in \\u00b7 Please run /login","total_cost_usd":0,"usage":{}}')
    return subprocess.CompletedProcess(cmd, 1, stdout=env, stderr="")


try:
    J.shutil.which = lambda _x: "/usr/local/bin/claude"
    J.subprocess.run = _fake_run_success
    v = J.judge_postpatch(POST_EVID, J.JudgeConfig(backend="claude-cli"))
    check("real envelope parsed -> doubled_sentence via claude-cli, cost surfaced",
          v.verdict == "doubled_sentence" and v.backend == "claude-cli" and v.cost_usd == 0.0012)

    J.subprocess.run = _fake_run_not_logged_in
    v = J.judge_postpatch(POST_EVID, J.JudgeConfig(backend="claude-cli"))
    check("is_error envelope ('Not logged in') -> graceful unavailable",
          v.verdict == "unavailable" and v.needs_human_listen)
finally:
    J.shutil.which, J.subprocess.run = _orig_which, _orig_run

print()
if _fail:
    print(f"FAILED: {_fail} check(s)")
    sys.exit(1)
print("ALL LLM-JUDGE CHECKS PASSED")
