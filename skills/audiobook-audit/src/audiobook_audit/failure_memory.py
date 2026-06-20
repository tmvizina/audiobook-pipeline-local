"""Failure-shape memory — the GROWING half of the QA design.

A small, git-tracked store of the *signature* of each recurring TTS defect
(`trailing_truncation`, `missing_dialogue`, ...). Tier-1 stays a steady
instrument; this is what accumulates as audits confirm new defect shapes.

Design decisions (see docs/qa-agent/02-failure-memory-schema.md):
  * Storage = ONE JSON file per `type_id` under a memory dir (default
    ``docs/qa-agent/failure-memory/``). Human-diffable, mergeable, no DB. A
    generated ``_index.json`` is a roll-up; ``_proposed/`` holds agent
    proposals awaiting approval; ``_samples/<type_id>.jsonl`` holds the measured
    feature vectors of CONFIRMED true positives so ``signatures`` can be
    *recomputed from data* rather than hand-set.
  * ``signatures`` feed tier-1 as ADVISORY only and ground the tier-2 agent;
    they never move a tier-1 threshold on their own (that is a separate,
    approved gate-proposal — see docs/qa-agent/05).
  * ``embedding_ref`` stays None until a vector store exists.

Pure stdlib + pydantic; no audio, no network — unit-testable without a real run.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

__all__ = [
    "Signature", "Example", "FailureType", "FailureMemory",
    "default_memory_dir", "PROMOTE_MIN_OCCURRENCES", "PROMOTE_MIN_PRECISION",
    "RETIRE_PRECISION", "RETIRE_WINDOW",
]

# --- lifecycle constants (docs/qa-agent/02 §lifecycle; calibrate on the reaudit) ---
PROMOTE_MIN_OCCURRENCES = 8        # candidate -> active needs >= this many confirmed TPs
PROMOTE_MIN_PRECISION = 0.85       # ...and precision at/above this
RETIRE_PRECISION = 0.60            # active -> retired if precision falls below this
RETIRE_WINDOW = 20                 # ...measured over the trailing N instances

Status = ("active", "candidate", "retired")
Severity = ("high", "low")
Label = ("true_positive", "false_positive")


def _today() -> str:
    return date.today().isoformat()


class Signature(BaseModel):
    """One observed range from CONFIRMED instances. value may be num/bool/str/list."""
    op: str                                  # > | >= | < | <= | == | in
    value: Any
    unit: Optional[str] = None
    note: Optional[str] = None


class Example(BaseModel):
    book_id: str
    chunk_id: str
    clip_uri: str
    label: str = "true_positive"             # true_positive | false_positive
    issue_id: Optional[str] = None
    note: Optional[str] = None


class FailureType(BaseModel):
    """One failure-memory entry. Field set is the SCHEMA CONTRACT — do not redesign."""
    type_id: str
    version: int = 1
    status: str = "candidate"                # active | candidate | retired
    description: str = ""
    severity: str = "high"                   # high = always regenerate; low = log only
    first_seen: str = Field(default_factory=_today)
    last_updated: str = Field(default_factory=_today)
    occurrences: int = 0                     # confirmed true positives
    false_positives: int = 0                 # confirmed wrongly-flagged
    signatures: Dict[str, Signature] = Field(default_factory=dict)
    llm_cues: List[str] = Field(default_factory=list)
    examples: List[Example] = Field(default_factory=list)
    exclusions: List[str] = Field(default_factory=list)
    embedding_ref: Optional[str] = None      # populate when a vector store is added
    tags: List[str] = Field(default_factory=list)

    # --- derived signals ---------------------------------------------------
    def precision(self) -> float:
        """occurrences / (occurrences + false_positives). 1.0 with no data yet."""
        denom = self.occurrences + self.false_positives
        return 1.0 if denom == 0 else self.occurrences / denom

    def should_promote(self) -> bool:
        return (self.status == "candidate"
                and self.occurrences >= PROMOTE_MIN_OCCURRENCES
                and self.precision() >= PROMOTE_MIN_PRECISION)

    def should_retire(self) -> bool:
        # Only an active type retires; needs enough signal to judge.
        denom = self.occurrences + self.false_positives
        return (self.status == "active"
                and denom >= RETIRE_WINDOW
                and self.precision() < RETIRE_PRECISION)


def default_memory_dir(start: Optional[Path] = None, *, max_hops: int = 9) -> Optional[Path]:
    """Walk up from ``start`` (cwd if None) for ``docs/qa-agent/failure-memory``."""
    cur = Path(start or Path.cwd()).resolve()
    for _ in range(max_hops):
        cand = cur / "docs" / "qa-agent" / "failure-memory"
        if cand.is_dir():
            return cand
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


class FailureMemory:
    """In-memory view of a failure-memory directory (one <type_id>.json per type)."""

    def __init__(self, types: Optional[Dict[str, FailureType]] = None,
                 dir: Optional[Path] = None):
        self.types: Dict[str, FailureType] = types or {}
        self.dir: Optional[Path] = Path(dir) if dir else None

    # --- io ----------------------------------------------------------------
    @classmethod
    def load(cls, dir: Path) -> "FailureMemory":
        """Load every ``<type_id>.json`` in ``dir`` (skips ``_index.json`` and any
        ``_*`` helper file/dir). Returns an empty memory if the dir is absent."""
        d = Path(dir)
        types: Dict[str, FailureType] = {}
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                if p.name.startswith("_"):
                    continue
                try:
                    ft = FailureType.model_validate_json(p.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001 — a bad file must not crash the audit
                    raise ValueError(f"bad failure-memory entry {p.name}: {e}") from e
                types[ft.type_id] = ft
        return cls(types, dir=d)

    def save(self, dir: Optional[Path] = None) -> None:
        """Write each entry to ``<type_id>.json`` (stable key order) + regenerate
        ``_index.json``. ``type_id`` is the filename — stable, never reused."""
        d = Path(dir or self.dir)
        if d is None:
            raise ValueError("no directory to save to")
        d.mkdir(parents=True, exist_ok=True)
        for ft in self.types.values():
            (d / f"{ft.type_id}.json").write_text(
                json.dumps(ft.model_dump(), indent=2, ensure_ascii=False, sort_keys=False) + "\n",
                encoding="utf-8",
            )
        self._write_index(d)

    def _write_index(self, d: Path) -> None:
        index = {
            "generated": _today(),
            "types": [
                {"type_id": ft.type_id, "status": ft.status, "severity": ft.severity,
                 "version": ft.version, "occurrences": ft.occurrences,
                 "false_positives": ft.false_positives, "precision": round(ft.precision(), 4),
                 "tags": ft.tags}
                for ft in sorted(self.types.values(), key=lambda t: t.type_id)
            ],
        }
        (d / "_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")

    # --- queries -----------------------------------------------------------
    def get(self, type_id: str) -> Optional[FailureType]:
        return self.types.get(type_id)

    def all(self) -> List[FailureType]:
        return list(self.types.values())

    def active(self) -> List[FailureType]:
        return [t for t in self.types.values() if t.status == "active"]

    def candidates(self) -> List[FailureType]:
        return [t for t in self.types.values() if t.status == "candidate"]

    def detectable(self) -> List[FailureType]:
        """Active + candidate (what tier-2 looks for; retired types only inform exclusions)."""
        return [t for t in self.types.values() if t.status in ("active", "candidate")]

    def by_tag(self, tag: str) -> List[FailureType]:
        return [t for t in self.types.values() if tag in t.tags]

    def add(self, ft: FailureType) -> None:
        self.types[ft.type_id] = ft

    # --- lifecycle ---------------------------------------------------------
    def record_confirmation(
        self, type_id: str, *, is_true_positive: bool,
        features: Optional[Dict[str, Any]] = None,
        now: Optional[str] = None, samples_dir: Optional[Path] = None,
    ) -> FailureType:
        """A human/triage confirmation moved a count. Optionally persist the
        measured ``features`` of a confirmed TP to ``_samples/<type_id>.jsonl`` so
        ``recompute_signatures`` can rebuild ranges from data."""
        ft = self.types[type_id]
        if is_true_positive:
            ft.occurrences += 1
            if features is not None:
                self._append_sample(type_id, features, samples_dir)
        else:
            ft.false_positives += 1
        ft.last_updated = now or _today()
        return ft

    def _samples_dir(self, samples_dir: Optional[Path]) -> Optional[Path]:
        if samples_dir is not None:
            return Path(samples_dir)
        if self.dir is not None:
            return self.dir / "_samples"
        return None

    def _append_sample(self, type_id: str, features: Dict[str, Any],
                       samples_dir: Optional[Path]) -> None:
        sd = self._samples_dir(samples_dir)
        if sd is None:
            return
        sd.mkdir(parents=True, exist_ok=True)
        with (sd / f"{type_id}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(features, ensure_ascii=False) + "\n")

    def read_samples(self, type_id: str, samples_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
        sd = self._samples_dir(samples_dir)
        p = (sd / f"{type_id}.jsonl") if sd else None
        if not p or not p.exists():
            return []
        out: List[Dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def recompute_signatures(
        self, type_id: str, *, samples_dir: Optional[Path] = None,
        now: Optional[str] = None, min_samples: int = 3,
    ) -> FailureType:
        """Recompute NUMERIC signature thresholds from confirmed-TP samples.

        For each numeric signature whose key appears in the samples, keep the
        ``op`` and move ``value`` to a robust bound over the observed values:
          op '<'/'<=': the 90th-percentile observed value (loose upper bound)
          op '>'/'>=': the 10th-percentile observed value (loose lower bound)
        Non-numeric signatures (e.g. ``== 'synth_drop'``) are left untouched.
        Bumps ``version`` only when something changed. No-op below ``min_samples``.
        """
        ft = self.types[type_id]
        samples = self.read_samples(type_id, samples_dir)
        if len(samples) < min_samples:
            return ft
        changed = False
        for key, sig in ft.signatures.items():
            vals = [s[key] for s in samples
                    if key in s and isinstance(s[key], (int, float)) and not isinstance(s[key], bool)]
            if len(vals) < min_samples:
                continue
            vals.sort()
            if sig.op in ("<", "<="):
                new_val = _percentile(vals, 0.90)
            elif sig.op in (">", ">="):
                new_val = _percentile(vals, 0.10)
            else:
                continue
            new_val = round(new_val, 4)
            if new_val != sig.value:
                sig.value = new_val
                changed = True
        if changed:
            ft.version += 1
            ft.last_updated = now or _today()
        return ft

    # --- proposals (agent write-back; NOT auto-applied) --------------------
    def propose_candidate(self, ft: FailureType, *, dir: Optional[Path] = None) -> Path:
        """Write an agent-proposed candidate type / signature diff to
        ``_proposed/<type_id>.json`` for author review. Never enters the live
        memory until approved (moved into the dir as ``<type_id>.json``)."""
        base = Path(dir or self.dir)
        if base is None:
            raise ValueError("no directory for proposals")
        pdir = base / "_proposed"
        pdir.mkdir(parents=True, exist_ok=True)
        path = pdir / f"{ft.type_id}.json"
        path.write_text(json.dumps(ft.model_dump(), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        return path


def _percentile(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list (q in [0,1])."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 >= len(sorted_vals):
        return float(sorted_vals[-1])
    return float(sorted_vals[lo] + (sorted_vals[lo + 1] - sorted_vals[lo]) * frac)
