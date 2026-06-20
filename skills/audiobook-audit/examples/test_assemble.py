"""Standalone tests for post-audit chapter assembly.

Run: python tools/audiobook-audit/examples/test_assemble.py
No ffmpeg / no real audio needed: forces the copy-fallback path and uses temp
dummy files. Exits 1 on any failure.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import audiobook_audit.assemble as A  # noqa: E402
from audiobook_audit.assemble import chapter_of, assemble_completed_chapters  # noqa: E402

_failures = []


def check(label, cond, got=None):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}" + ("" if cond else f"   (got: {got!r})"))
    if not cond:
        _failures.append(label)


# --- chapter_of -----------------------------------------------------------
check("chapter_of: ch07_0002 -> ch07", chapter_of("ch07_0002") == "ch07", chapter_of("ch07_0002"))
check("chapter_of: interlude ch07_5_0001 -> ch07_5", chapter_of("ch07_5_0001") == "ch07_5", chapter_of("ch07_5_0001"))
check("chapter_of: ch00_0010 -> ch00", chapter_of("ch00_0010") == "ch00")
check("chapter_of: Part divider ch19_6_0001 -> ch19_6", chapter_of("ch19_6_0001") == "ch19_6")

# --- assemble (copy-fallback: force ffmpeg absent) -------------------------
_orig_which = A.shutil.which
A.shutil.which = lambda name: None  # force the no-ffmpeg copy path
try:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "audio"
        src.mkdir()
        ids = ["ch07_0002", "ch07_0001", "ch07_5_0001", "ch08_0001"]
        pairs = []
        for cid in ids:
            p = src / f"{cid}.mp3"
            p.write_bytes(b"FAKEMP3")
            pairs.append((cid, str(p)))
        # one chunk with a missing audio file -> should be skipped, not crash
        pairs.append(("ch09_0001", str(src / "missing.mp3")))

        completed = td / "completed"
        written = assemble_completed_chapters(pairs, completed, log=lambda m: None)

        check("assemble: returns 3 chapters with audio (ch07, ch07_5, ch08)",
              sorted(written) == ["ch07", "ch07_5", "ch08"], written)
        check("assemble: ch09 (all audio missing) NOT written",
              "ch09" not in written, written)
        check("assemble: copy-fallback put both ch07 chunks under completed/ch07/",
              (completed / "ch07" / "ch07_0001.mp3").exists()
              and (completed / "ch07" / "ch07_0002.mp3").exists(),
              list((completed / "ch07").glob("*")) if (completed / "ch07").exists() else None)
        check("assemble: interlude isolated under completed/ch07_5/",
              (completed / "ch07_5" / "ch07_5_0001.mp3").exists())
        check("assemble: ch07 chunk did NOT leak into ch07_5",
              not (completed / "ch07_5" / "ch07_0001.mp3").exists())
finally:
    A.shutil.which = _orig_which

print()
if _failures:
    print(f"{len(_failures)} FAILURE(S): {_failures}")
    sys.exit(1)
print("ALL ASSEMBLE TESTS PASSED")
