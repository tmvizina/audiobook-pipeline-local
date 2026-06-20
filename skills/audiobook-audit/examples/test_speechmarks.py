"""Standalone tests for the speechmark loader (Strategy 6).

Run: python tools/audiobook-audit/examples/test_speechmarks.py
No pytest dependency — mirrors examples/test_phase1_guard.py style. Exits 1 on
any failure. Uses a synthetic fixture (examples/fixtures/sample.speechmarks.json)
so it never touches live audio that a generation might overwrite.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))

from audiobook_audit.speechmarks import (  # noqa: E402
    load_speechmarks,
    speechmark_path_for_audio,
)

FIXTURE = HERE / "fixtures" / "sample.speechmarks.json"

_failures = []


def check(label, cond, got=None):
    status = "PASS" if cond else "FAIL"
    line = f"[{status}] {label}"
    if not cond:
        line += f"   (got: {got!r})"
        _failures.append(label)
    print(line)


# --- load -----------------------------------------------------------------
sm = load_speechmarks(FIXTURE)
check("loads the fixture", sm is not None, sm)
check("parses all 9 word objects", sm is not None and len(sm.words) == 9,
      None if sm is None else len(sm.words))
check("missing file -> None (coverage fallback)",
      load_speechmarks(HERE / "fixtures" / "does_not_exist.speechmarks.json") is None)
check("sibling path helper",
      speechmark_path_for_audio(Path("/x/ch07_0002.mp3")).name == "ch07_0002.speechmarks.json",
      speechmark_path_for_audio(Path("/x/ch07_0002.mp3")).name)

# --- locate: clean multi-word unit anchors to exact ms span ----------------
span = sm.locate("Gilbert looked at the Shield") if sm else None
check("locate() returns a span for a clean unit", span is not None, span)
check("locate() start == first word start (0.0s)", span is not None and span[0] == 0.0, span)
check("locate() end == last word end (1.4s)", span is not None and abs(span[1] - 1.4) < 1e-9, span)
check("locate() granularity is engine_word_object",
      span is not None and span[2] == "engine_word_object", span)

# punctuation-insensitive: "Shield." normalizes to "shield"
check("locate() tolerates trailing punctuation in source",
      sm is not None and sm.locate("the Shield.") == sm.locate("the shield"),
      None if sm is None else (sm.locate("the Shield."), sm.locate("the shield")))

# single clean word
one = sm.locate("Gilbert") if sm else None
check("locate() single word -> (0.0, 0.4)",
      one is not None and one[0] == 0.0 and abs(one[1] - 0.4) < 1e-9, one)

# --- locate: merged short line has NO independent boundary -> None ----------
# '"fist," he said.\n\n' is ONE merged word object; "he said" starts mid-object.
check("locate() returns None for a unit merged inside one word object (honest fallback)",
      sm is not None and sm.locate("he said") is None,
      None if sm is None else sm.locate("he said"))

# --- present_in_value: lenient, tolerates merges ---------------------------
check("present_in_value() True for a clean unit",
      sm is not None and sm.present_in_value("Gilbert looked"), None)
check("present_in_value() True even when MERGED (he said)",
      sm is not None and sm.present_in_value("he said"), None)
check("present_in_value() False for an absent unit (prep_drop candidate)",
      sm is not None and not sm.present_in_value("dragons descended"), None)

# --- advisory anomalies ----------------------------------------------------
adj = sm.adjacent_identical_tokens() if sm else []
check("adjacent_identical_tokens() finds the MORT-lok pair",
      len(adj) == 1 and adj[0][0] == "MORT-lok", adj)
check("adjacent pair spans 2600->3600 ms", adj and adj[0][1] == 2600 and adj[0][2] == 3600, adj)

nz = sm.near_zero_duration_words(threshold_ms=60) if sm else []
check("near_zero_duration excludes the 42ms punctuation token (no false flag)",
      nz == [], nz)

# --- list-form top level still parses --------------------------------------
import json  # noqa: E402
list_form = json.loads(FIXTURE.read_text(encoding="utf-8"))
from audiobook_audit.speechmarks import SpeechMarks  # noqa: E402
sm2 = SpeechMarks.from_obj([list_form])
check("from_obj() accepts a list of sentence objects",
      sm2 is not None and len(sm2.words) == 9, None if sm2 is None else len(sm2.words))
check("from_obj() rejects junk -> None", SpeechMarks.from_obj({"nope": 1}) is None)

# --- annotate_issues: layering onto duck-typed issues ----------------------
from types import SimpleNamespace  # noqa: E402
from audiobook_audit.speechmarks import annotate_issues  # noqa: E402


def _issue(**kw):
    base = dict(type="missing_sentence", source_text="", estimated_start_seconds=0.0,
                estimated_end_seconds=0.0, timestamp_confidence="unknown",
                anchor_source=None, present_in_value=None, present_in_whisper=None,
                input_presence_verdict=None)
    base.update(kw)
    return SimpleNamespace(**base)


mang = _issue(type="mangled_sentence", source_text="Gilbert looked at the Shield")
miss_absent = _issue(type="missing_sentence", source_text="dragons descended")
miss_merged = _issue(type="missing_sentence", source_text="he said")
annotate_issues([mang, miss_absent, miss_merged], sm)

check("annotate: mangled clean unit -> speechmark_exact + speechmark anchor",
      mang.timestamp_confidence == "speechmark_exact" and mang.anchor_source == "speechmark", mang)
check("annotate: mangled gets exact start 0.0", mang.estimated_start_seconds == 0.0, mang.estimated_start_seconds)
check("annotate: present-in-both defers to S1 (verdict present_in_both)",
      mang.present_in_value is True and mang.present_in_whisper is True
      and mang.input_presence_verdict == "present_in_both", mang)
check("annotate: absent line -> whisper_neighbor + prep_drop candidate",
      miss_absent.anchor_source == "whisper_neighbor" and miss_absent.present_in_value is False
      and miss_absent.input_presence_verdict == "prep_drop", miss_absent)
check("annotate: merged-but-present missing -> synth_drop, no exact span",
      miss_merged.anchor_source == "whisper_neighbor" and miss_merged.present_in_value is True
      and miss_merged.present_in_whisper is False
      and miss_merged.input_presence_verdict == "synth_drop", miss_merged)
check("annotate: None marks is a no-op (coverage fallback)",
      annotate_issues([mang], None) is not None)

# --- S6 value-adapter: respelling survives via the normalize callable ----
import re as _re  # noqa: E402
# A respelled name tokenized across word objects, as Speechify emits it.
respelled = SpeechMarks.from_obj({"type": "sentence", "value": "Greet DAH-si warmly.", "chunks": [
    {"type": "word", "value": "Greet", "start": 0, "end": 5, "start_time": 0, "end_time": 300},
    {"type": "word", "value": "DAH-si", "start": 6, "end": 12, "start_time": 300, "end_time": 800},
    {"type": "word", "value": "warmly.", "start": 13, "end": 20, "start_time": 800, "end_time": 1300},
]})
# Fake reverse-pronunciation normalizer: respelling -> natural ("DAH-si" -> "Dossi").
def _fake_norm(t):
    return _re.sub(r"dah-?si", "dossi", t.lower())

check("value-adapter: respelled name MISSES without normalize (prep_drop candidate)",
      respelled.present_in_value("Dossi") is False)
check("value-adapter: respelled name MATCHES with the reverse-map normalize",
      respelled.present_in_value("Dossi", normalize=_fake_norm) is True)
check("value-adapter: plain word still matches with normalize on",
      respelled.present_in_value("Greet", normalize=_fake_norm) is True)
check("value-adapter: genuinely absent word still False with normalize on",
      respelled.present_in_value("dragons", normalize=_fake_norm) is False)
# annotate threads the normalizer through to the verdict
_iss = _issue(type="missing_sentence", source_text="Dossi")
annotate_issues([_iss], respelled, normalize=_fake_norm)
check("value-adapter: annotate uses normalize -> present_in_value True -> synth_drop",
      _iss.present_in_value is True and _iss.input_presence_verdict == "synth_drop", _iss)

# --- S6 localization-determinism sizing (classify_units) -------------------
stats = sm.classify_units([
    "Gilbert looked at the Shield",  # locatable (clean word objects)
    "he said",                        # merged (present in value, no independent boundary)
    "dragons descended",              # absent (prep_drop candidate)
])
check("classify_units: 1 locatable / 1 merged / 1 absent",
      stats["locatable"] == 1 and stats["merged"] == 1 and stats["absent"] == 1, stats)
check("classify_units: determinism_ratio = 1/3",
      abs(stats["determinism_ratio"] - 1 / 3) < 1e-9, stats["determinism_ratio"])
check("classify_units: empty list -> ratio 0.0, total 0",
      sm.classify_units([]) == {"locatable": 0, "merged": 0, "absent": 0, "total": 0, "determinism_ratio": 0.0})

print()
if _failures:
    print(f"{len(_failures)} FAILURE(S): {_failures}")
    sys.exit(1)
print("ALL SPEECHMARK TESTS PASSED")
