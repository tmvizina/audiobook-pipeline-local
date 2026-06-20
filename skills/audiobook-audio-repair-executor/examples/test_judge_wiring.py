#!/usr/bin/env python3
"""Wiring test: the judge hooks correctly override grades and veto inserts.

Monkeypatches the judge calls inside repair_executor so no login is needed; the
goal is to prove the *integration* (grade override on doubled_*, status veto on
present), not the model itself.

Run:  python3 examples/test_judge_wiring.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))

import repair_executor as RE  # noqa: E402
from _common import OutputLayout, RepairIssue  # noqa: E402
from llm_judge import JudgeConfig, Verdict  # noqa: E402

_fail = 0


def check(label, cond, detail=""):
    global _fail
    if not cond:
        _fail += 1
    print(f"  [{'ok  ' if cond else 'FAIL'}] {label}" + (f"  — {detail}" if detail and not cond else ""))


def quiet_log(kind, msg):
    pass


CFG = JudgeConfig(backend="off")


# ---------------------------------------------------------------------------
print("post-patch judge folds verdict into the grade:")
with tempfile.TemporaryDirectory() as d:
    layout = OutputLayout(Path(d))
    layout.ensure()

    # Two issues that grading already marked (A / A); one is actually doubled.
    doubled = RepairIssue(issue_id="c_001", chapter_id="c", status="validated",
                          repair_text="The road had not forgiven them.", post_repair_grade="A")
    clean = RepairIssue(issue_id="c_002", chapter_id="c", status="validated",
                        repair_text="It had only waited.", post_repair_grade="A")
    for iss, txt in ((doubled, "the road had not forgiven them the road had not forgiven them"),
                     (clean, "it had only waited")):
        (layout.windows_dir / f"{iss.issue_id}_window_whisper.json").write_text(
            json.dumps({"text": txt}), encoding="utf-8")

    verdicts = {
        "c_001": Verdict("doubled_sentence", "rollback", rationale="line read twice", needs_human_listen=True),
        "c_002": Verdict("clean_fix", "accept"),
    }
    _orig = RE.judge_postpatch
    try:
        RE.judge_postpatch = lambda ev, cfg: verdicts[
            "c_001" if "forgiven" in ev["source_text"] else "c_002"]
        flagged = RE.post_patch_judge([doubled, clean], layout, CFG, quiet_log)
    finally:
        RE.judge_postpatch = _orig

    check("doubled_sentence -> grade overridden to F", doubled.post_repair_grade == "F", doubled.post_repair_grade)
    check("doubled_sentence -> needs_human_listen", doubled.needs_human_listen)
    check("doubled_sentence -> verdict recorded", doubled.llm_verdict == "doubled_sentence")
    check("clean_fix -> grade left at A", clean.post_repair_grade == "A")
    check("flagged count == 1", flagged == 1, flagged)

print("\npre-patch veto skips a present insert:")
present = RepairIssue(issue_id="c_010", chapter_id="c", status="planned", patch_strategy="insert",
                      repair_text="The dragon circled overhead.",
                      observed_text="the wind rose and the dragon circled overhead and night fell")
absent = RepairIssue(issue_id="c_011", chapter_id="c", status="planned", patch_strategy="insert",
                     repair_text="Silence fell across the valley.",
                     observed_text="the wind rose and night fell over the quiet hills below")
_orig = RE.judge_prepatch
try:
    RE.judge_prepatch = lambda ev, cfg: (
        Verdict("present", "skip_repair", rationale="already there")
        if "dragon" in ev["source_text"]
        else Verdict("absent", "accept"))
    vetoed = RE.pre_patch_veto([present, absent], CFG, quiet_log)
finally:
    RE.judge_prepatch = _orig

check("present insert -> status ignored (won't be patched)", present.status == "ignored", present.status)
check("absent insert -> stays planned", absent.status == "planned", absent.status)
check("vetoed count == 1", vetoed == 1, vetoed)

print()
if _fail:
    print(f"FAILED: {_fail} check(s)")
    sys.exit(1)
print("ALL JUDGE-WIRING CHECKS PASSED")
