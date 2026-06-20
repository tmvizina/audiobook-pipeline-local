"""Standalone tests for speechmark_repair (S3 repair-side candidate marks).

Run: python tools/audiobook-audio-repair-executor/scripts/test_speechmark_repair.py
No pytest dependency. Exits 1 on any failure. Uses inline synthetic marks so it
never calls Speechify or touches live audio.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from speechmark_repair import (  # noqa: E402
    candidate_completeness,
    candidate_content_bounds_ms,
    candidate_cadence_wps,
    candidate_has_doubling,
    candidate_accepted,
    generate_best_of_n,
    score_candidate,
    select_best_index,
)

_failures = []


def check(label, cond, got=None):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}" + ("" if cond else f"   (got: {got!r})"))
    if not cond:
        _failures.append(label)


def _w(value, s, e):
    return {"type": "word", "value": value, "start_time": s, "end_time": e}


# A clean 3-word candidate for "Sellswords?" expanded to a phrase.
clean = {"type": "sentence", "value": "They were sellswords.", "chunks": [
    _w("They", 0, 300), _w("were", 300, 600), _w("sellswords.", 600, 1200),
]}
# Same but with a doubled word and a trailing punctuation-only token.
doubled = {"type": "sentence", "value": "They were were sellswords. \"", "chunks": [
    _w("They", 0, 300), _w("were", 300, 600), _w("were", 600, 900),
    _w("sellswords.", 900, 1500), _w("\"", 1500, 1540),
]}
# Missing a requested word ("were" dropped).
incomplete = {"type": "sentence", "value": "They sellswords.", "chunks": [
    _w("They", 0, 300), _w("sellswords.", 300, 900),
]}

# --- content bounds (trim address) ----------------------------------------
check("bounds: clean -> (0, 1200)", candidate_content_bounds_ms(clean) == (0, 1200),
      candidate_content_bounds_ms(clean))
check("bounds: trailing punctuation token excluded from end bound (-> 1500, not 1540)",
      candidate_content_bounds_ms(doubled) == (0, 1500), candidate_content_bounds_ms(doubled))
check("bounds: empty marks -> None", candidate_content_bounds_ms({"chunks": []}) is None)

# --- completeness (selection signal) --------------------------------------
check("completeness: full contiguous render -> 1.0",
      candidate_completeness(clean, "They were sellswords") == 1.0,
      candidate_completeness(clean, "They were sellswords"))
check("completeness: dropped word -> < 1.0 (2/3)",
      abs(candidate_completeness(incomplete, "They were sellswords") - 2 / 3) < 1e-9,
      candidate_completeness(incomplete, "They were sellswords"))
check("completeness: empty requested -> 1.0", candidate_completeness(clean, "") == 1.0)

# --- doubling guard --------------------------------------------------------
check("doubling: clean -> False", candidate_has_doubling(clean) is False)
check("doubling: doubled 'were were' -> True", candidate_has_doubling(doubled) is True)

# --- cadence ---------------------------------------------------------------
wps = candidate_cadence_wps(clean)
check("cadence: clean ~2.5 wps (3 words over 1.2s)", wps is not None and abs(wps - 2.5) < 1e-6, wps)
check("cadence: single word -> None", candidate_cadence_wps({"chunks": [_w("hi", 0, 100)]}) is None)

# --- list-form marks parse -------------------------------------------------
check("list-form marks: bounds still computed",
      candidate_content_bounds_ms([clean]) == (0, 1200), candidate_content_bounds_ms([clean]))

# --- best-of-N (S3 Change A) — fake generator, NO network --------------------
REQ = "They were sellswords"
incomplete2 = {"type": "sentence", "value": "sellswords.", "chunks": [_w("sellswords.", 0, 600)]}  # 1/3


class _FakeGen:
    """Scripted generator: returns successive (audio, marks); repeats the last."""
    def __init__(self, scripted):
        self._s = list(scripted)
        self.calls = 0

    def synthesize_with_marks(self, text):
        item = self._s[min(self.calls, len(self._s) - 1)]
        self.calls += 1
        return item


# scoring / gate / selection units
check("score_candidate: clean -> quality 1.0, not doubled",
      score_candidate(clean, REQ)["quality"] == 1.0 and score_candidate(clean, REQ)["doubled"] is False)
check("score_candidate: doubled -> quality penalized (0.5)",
      abs(score_candidate(doubled, REQ)["quality"] - 0.5) < 1e-9, score_candidate(doubled, REQ)["quality"])
check("score_candidate: no marks -> quality None",
      score_candidate(None, REQ)["quality"] is None)
check("candidate_accepted: clean accepted", candidate_accepted(score_candidate(clean, REQ)) is True)
check("candidate_accepted: doubled rejected", candidate_accepted(score_candidate(doubled, REQ)) is False)
check("candidate_accepted: incomplete rejected", candidate_accepted(score_candidate(incomplete, REQ)) is False)
check("select_best_index: prefers higher completeness",
      select_best_index([score_candidate(incomplete2, REQ), score_candidate(incomplete, REQ)]) == 1)

# 1) clean first take -> accepted in 1 draw
r = generate_best_of_n(_FakeGen([(b"a", clean)]), REQ, n=3)
check("best-of-N: clean first take -> accepted, draws_used=1",
      r["accepted"] and r["draws_used"] == 1 and r["chosen_index"] == 0, r)

# 2) incomplete then clean -> picks #2, stops at 2 draws
g = _FakeGen([(b"a", incomplete), (b"b", clean)])
r = generate_best_of_n(g, REQ, n=3)
check("best-of-N: incomplete->clean picks #2 in 2 draws (early stop)",
      r["accepted"] and r["draws_used"] == 2 and r["chosen_index"] == 1, r)

# 3) all incomplete -> not accepted, picks highest completeness, uses full budget
r = generate_best_of_n(_FakeGen([(b"a", incomplete), (b"b", incomplete2)]), REQ, n=2)
check("best-of-N: no acceptable -> accepted False, picks best (2/3 over 1/3), draws=2",
      r["accepted"] is False and r["draws_used"] == 2 and r["chosen_index"] == 0, r)

# 4) doubled rejected in favor of clean
r = generate_best_of_n(_FakeGen([(b"a", doubled), (b"b", clean)]), REQ, n=3)
check("best-of-N: doubled rejected, clean chosen",
      r["accepted"] and r["chosen_index"] == 1, r)

# 5) no marks on first -> short-circuit (don't burn draws)
g = _FakeGen([(b"a", None), (b"b", clean)])
r = generate_best_of_n(g, REQ, n=5)
check("best-of-N: markless first -> short-circuits at 1 draw (no wasted calls)",
      r["draws_used"] == 1 and r["accepted"] is False and g.calls == 1, r)

# 6) retries budget reaches a late-good take
r = generate_best_of_n(_FakeGen([(b"a", incomplete), (b"b", incomplete), (b"c", clean)]), REQ, n=1, retries=2)
check("best-of-N: retries find a good take at draw 3",
      r["accepted"] and r["draws_used"] == 3 and r["chosen_index"] == 2, r)

# 7) n=1 default makes exactly one call (no extra Speechify load)
g = _FakeGen([(b"a", incomplete)])
generate_best_of_n(g, REQ, n=1)
check("best-of-N: n=1 default -> exactly one generator call", g.calls == 1, g.calls)

print()
if _failures:
    print(f"{len(_failures)} FAILURE(S): {_failures}")
    sys.exit(1)
print("ALL SPEECHMARK-REPAIR TESTS PASSED")
