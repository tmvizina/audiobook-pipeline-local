# Repair report — chapter_05

*Generated 2026-06-12T05:42:11+00:00*

- Patched audio: `audiobook_repairs/chapter_05/patched/chapter_05_repaired_v001.wav`
- Issues reviewed: 6
- Repaired: 4
- Needs manual review: 1
- Ignored: 1
- Errors: 0

## Grade summary

| Grade | Count |
|-------|-------|
| A | 3 |
| B | 1 |
| C | 0 |
| D | 0 |
| F | 0 |
| Manual Review | 1 |

## Issue ch05_missing_003

- Status: **graded**
- Decision: regenerate
- Patch strategy: insert
- Post-repair grade: **A**
- Confidences — restored: 0.96, placement: 0.91, transition: 0.88

### Expected text

> The road had not forgiven them. It had only waited.

### Repair text (sent to TTS)

> The road had not forgiven them. It had only waited.

_Notes:_ place before the line beginning "The road narrowed..."

## Issue ch05_truncated_004

- Status: **graded**
- Decision: regenerate
- Patch strategy: append
- Post-repair grade: **A**
- Confidences — restored: 0.94, placement: 0.86, transition: 0.82

### Expected text

> and from somewhere beyond the ledger, she heard a horn.

### Repair text (sent to TTS)

>  she heard a horn.

## Issue ch05_mispronunciation_007

- Status: **graded**
- Decision: replace
- Patch strategy: replace
- Post-repair grade: **B**
- Confidences — restored: 0.81, placement: 0.78, transition: 0.71

_Notes:_ pronunciation should be "Sair-LOON", not "SAYer-loon"

## Issue ch05_hallucinated_009

- Status: **ignored**
- Decision: ignore
- Patch strategy: replace
- Post-repair grade: **—**

_Notes:_ acceptable paraphrase — not worth a repair.

## Issue ch05_chunk_023_corrupt

- Status: **graded**
- Decision: regenerate
- Patch strategy: rebuild_from_chunks
- Post-repair grade: **A**
- Confidences — restored: 0.92, placement: 0.90, transition: 0.85

## Issue ch05_manual_repair_015

- Status: **graded**
- Decision: manual
- Patch strategy: insert
- Post-repair grade: **Manual Review**
- ⚠️  Needs human listen
- Confidences — restored: 0.88, placement: 0.55, transition: 0.62

_Notes:_ placement confidence is borderline. The transcript shows the repair
landed roughly where intended, but the surrounding source-text words don't
quite align. Listen to ~1820-1830s to confirm.

---

## Recommended next action

Some repairs need a human listen before declaring the chapter done. Open the
patched audio, jump to the timestamps above, and verify by ear.
