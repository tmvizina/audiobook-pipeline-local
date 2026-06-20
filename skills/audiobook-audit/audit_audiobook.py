#!/usr/bin/env python3
"""Thin entry point. Real logic lives in `src/audiobook_audit/cli.py`."""
from __future__ import annotations

import faulthandler
import sys
from pathlib import Path

# Dump a native-crash traceback (e.g. ctranslate2/CUDA segfault during large-v3)
# to stderr so the parent captures where the audit subprocess died.
faulthandler.enable()

# Windows consoles default to cp1252, which can't encode the → / … in progress
# logs and crashes mid-run. Force UTF-8 on stdout/stderr before anything prints.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

# Make `src/` importable when running the file directly without installing.
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from audiobook_audit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
