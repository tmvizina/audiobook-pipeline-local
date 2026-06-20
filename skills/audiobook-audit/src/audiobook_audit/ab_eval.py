"""A/B evaluation harness — the gate before tier-2 is trusted (docs/qa-agent/06).

Compares two audit reports over the SAME holdout:
    A (baseline)  = tier-1 only
    B (candidate) = tier-1 + tier-2 + failure-memory
and reports precision/recall per failure type, net-new catches, new false
positives, agent cost, and the five must-pass falsifiers — including tier-1
invariance (every A flag must still be in B).

Pure stdlib; consumes the audit report JSON the pipeline already writes. Labels
are optional: with a labels file it computes precision/recall; without, it reports
A-vs-B deltas only (useful before tonight's reaudit produces confirmed labels).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["index_flags", "family_of", "tier1_invariance", "net_new",
           "precision_recall", "falsifier_checks", "compare", "render_markdown"]

# IssueType -> failure-memory family, for bucketing baseline (tier-1) flags that
# carry no memory_type_id. Best-effort; B's flags use their own memory_type_id.
INFER_FAMILY = {
    "missing_sentence": "missing_dialogue",
    "missing_phrase": "missing_dialogue",
    "missing_paragraph": "dropped_paragraph",
    "mangled_sentence": "garbled_word",
    "repeated_text": "spurious_noise",
    "extra_text": "spurious_noise",
    "low_similarity": None,
    "timestamp_uncertain": "trailing_truncation",
    "trailing_truncation": "trailing_truncation",
}


def _load(path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_flags(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten an AudiobookReport JSON into a flat flag list."""
    out: List[Dict[str, Any]] = []
    for ch in report.get("chunks", []) or []:
        cid = ch.get("chunk_id")
        for iss in ch.get("issues", []) or []:
            out.append({
                "chunk_id": cid,
                "issue_id": iss.get("issue_id"),
                "type": iss.get("type"),
                "memory_type_id": iss.get("memory_type_id"),
                "source_tier": iss.get("source_tier"),
                "start": iss.get("estimated_start_seconds", 0.0) or 0.0,
                "end": iss.get("estimated_end_seconds", 0.0) or 0.0,
                "confidence": iss.get("confidence", 0.0) or 0.0,
            })
    return out


def family_of(flag: Dict[str, Any]) -> Optional[str]:
    return flag.get("memory_type_id") or INFER_FAMILY.get(flag.get("type"))


def _overlap(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Span overlap, or chunk-level match when either side lacks a real span."""
    if a["chunk_id"] != b.get("chunk_id"):
        return False
    a0, a1, b0, b1 = a["start"], a["end"], b.get("start", 0.0), b.get("end", 0.0)
    if (a1 - a0) <= 0 or (b1 - b0) <= 0:
        return True  # no usable span on one side -> chunk-level
    return a1 >= b0 and a0 <= b1


def tier1_invariance(flags_a: List[Dict[str, Any]], flags_b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """FALSIFIER 5: every tier-1 (baseline) flag must still be present in B. Returns
    the A flags missing from B (must be empty). Matches by issue_id, else chunk+type+span."""
    b_ids = {f["issue_id"] for f in flags_b}
    missing = []
    for fa in flags_a:
        if fa["issue_id"] in b_ids:
            continue
        if any(fb.get("source_tier") != "tier2" and fb["chunk_id"] == fa["chunk_id"]
               and fb["type"] == fa["type"] and _overlap(fa, fb) for fb in flags_b):
            continue
        missing.append(fa)
    return missing


def net_new(flags_a: List[Dict[str, Any]], flags_b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flags B raised that A did not (the point of tier-2)."""
    out = []
    for fb in flags_b:
        if fb.get("source_tier") == "tier2":
            out.append(fb)
        elif not any(_overlap(fb, fa) and fb["type"] == fa["type"] for fa in flags_a):
            out.append(fb)
    return out


def precision_recall(flags: List[Dict[str, Any]], labels: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Per-family precision/recall against labels [{chunk_id, memory_type_id, label, span_ms?}]."""
    families = sorted({family_of(f) for f in flags if family_of(f)} |
                      {lb.get("memory_type_id") for lb in labels if lb.get("memory_type_id")})
    out: Dict[str, Dict[str, float]] = {}
    for fam in families:
        fam_flags = [f for f in flags if family_of(f) == fam]
        fam_labels = [lb for lb in labels if lb.get("memory_type_id") == fam]
        tp_labels = [lb for lb in fam_labels if lb.get("label") == "true_positive"]
        fp_labels = [lb for lb in fam_labels if lb.get("label") == "false_positive"]

        def matches(flag, lb) -> bool:
            span = lb.get("span_ms")
            lb_box = {"chunk_id": lb.get("chunk_id"),
                      "start": (span[0] / 1000.0) if span else 0.0,
                      "end": (span[1] / 1000.0) if span else 0.0}
            return _overlap(flag, lb_box)

        # recall over labels; precision over flags. An UNLABELED flag is "unknown",
        # NOT a false positive — FP means it matches a known false-positive label
        # (e.g. an exclusion). This keeps a partially-labeled holdout honest.
        caught = sum(1 for lb in tp_labels if any(matches(f, lb) for f in fam_flags))
        good = sum(1 for f in fam_flags if any(matches(f, lb) for lb in tp_labels))
        bad = sum(1 for f in fam_flags if any(matches(f, lb) for lb in fp_labels))
        precision = good / (good + bad) if (good + bad) else 1.0
        recall = caught / len(tp_labels) if tp_labels else 1.0
        out[fam] = {"precision": round(precision, 4), "recall": round(recall, 4),
                    "caught_labels": caught, "good_flags": good, "bad_flags": bad,
                    "tp": caught, "fp": bad, "labeled_tp": len(tp_labels), "flags": len(fam_flags)}
    return out


def falsifier_checks(flags_b: List[Dict[str, Any]], flags_a: List[Dict[str, Any]],
                     labels: List[Dict[str, Any]]) -> List[Tuple[str, bool, str]]:
    """The five must-pass falsifiers (docs/qa-agent/06). Returns (name, passed, detail)."""
    out: List[Tuple[str, bool, str]] = []
    # 5: tier-1 invariance.
    miss = tier1_invariance(flags_a, flags_b)
    out.append(("tier1_invariance", len(miss) == 0,
                "ok" if not miss else f"{len(miss)} tier-1 flag(s) dropped in B: {[m['issue_id'] for m in miss][:5]}"))
    # 3: garbled_word must NOT re-introduce the AM-rik concat-match exclusion.
    amrik = [f for f in flags_b if family_of(f) == "garbled_word"
             and any(lb.get("label") == "false_positive" and lb.get("chunk_id") == f["chunk_id"]
                     and lb.get("memory_type_id") == "garbled_word" for lb in labels)]
    out.append(("garbled_word_excludes_amrik", len(amrik) == 0,
                "ok" if not amrik else f"{len(amrik)} excluded respelling re-flagged"))
    # 1/2: recall on the two seed gaps must not regress vs A (needs labels).
    if labels:
        pr_a, pr_b = precision_recall(flags_a, labels), precision_recall(flags_b, labels)
        for fam in ("missing_dialogue", "trailing_truncation"):
            ra = pr_a.get(fam, {}).get("recall", 0.0)
            rb = pr_b.get(fam, {}).get("recall", 0.0)
            out.append((f"recall_not_regressed[{fam}]", rb >= ra,
                        f"A={ra} B={rb}"))
        # 4: aggregate precision must not drop (good flags / good+bad-vs-FP-labels).
        def agg_prec(pr):
            good = sum(v["good_flags"] for v in pr.values())
            bad = sum(v["bad_flags"] for v in pr.values())
            return good / (good + bad) if (good + bad) else 1.0
        pa, pb = agg_prec(pr_a), agg_prec(pr_b)
        out.append(("aggregate_precision_not_dropped", pb >= pa - 1e-9, f"A={pa:.3f} B={pb:.3f}"))
    return out


def compare(report_a: Dict[str, Any], report_b: Dict[str, Any],
            labels: Optional[List[Dict[str, Any]]] = None,
            *, cost_usd: float = 0.0, segments_investigated: Optional[int] = None) -> Dict[str, Any]:
    labels = labels or []
    fa, fb = index_flags(report_a), index_flags(report_b)
    nn = net_new(fa, fb)
    result = {
        "n_flags_a": len(fa), "n_flags_b": len(fb),
        "n_tier2_flags": sum(1 for f in fb if f.get("source_tier") == "tier2"),
        "net_new": len(nn),
        "net_new_by_family": _count_by(nn, family_of),
        "cost_usd": round(cost_usd, 4),
        "segments_investigated": segments_investigated,
        "falsifiers": [{"name": n, "passed": p, "detail": d}
                       for n, p, d in falsifier_checks(fb, fa, labels)],
    }
    if labels:
        result["precision_recall_a"] = precision_recall(fa, labels)
        result["precision_recall_b"] = precision_recall(fb, labels)
    result["all_falsifiers_passed"] = all(f["passed"] for f in result["falsifiers"])
    return result


def _count_by(flags, keyfn) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for f in flags:
        k = keyfn(f) or "unknown"
        out[k] = out.get(k, 0) + 1
    return out


def render_markdown(result: Dict[str, Any]) -> str:
    L = ["# A/B Evaluation — tier-1 vs tier-1+tier-2", "",
         f"- flags: A={result['n_flags_a']}  B={result['n_flags_b']}  "
         f"(tier-2: {result['n_tier2_flags']}, net-new: {result['net_new']})",
         f"- agent cost: ${result['cost_usd']}  segments investigated: {result['segments_investigated']}",
         f"- net-new by family: {result['net_new_by_family']}", ""]
    L.append("## Falsifiers")
    for f in result["falsifiers"]:
        L.append(f"- [{'PASS' if f['passed'] else 'FAIL'}] {f['name']} — {f['detail']}")
    L.append(f"\n**All falsifiers passed: {result['all_falsifiers_passed']}**")
    if "precision_recall_b" in result:
        L.append("\n## Precision / Recall (B)")
        L.append("| family | precision | recall | tp | fp | labeled_tp |")
        L.append("|---|--:|--:|--:|--:|--:|")
        for fam, m in sorted(result["precision_recall_b"].items()):
            L.append(f"| {fam} | {m['precision']} | {m['recall']} | {m['tp']} | {m['fp']} | {m['labeled_tp']} |")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="A/B eval: tier-1 vs tier-1+tier-2 audit reports.")
    p.add_argument("--report-a", type=Path, required=True, help="Baseline (tier-1-only) audit report JSON.")
    p.add_argument("--report-b", type=Path, required=True, help="Candidate (tier-1+tier-2) audit report JSON.")
    p.add_argument("--labels", type=Path, default=None, help="Optional labels JSON: {\"defects\":[{chunk_id,memory_type_id,label,span_ms?}]}.")
    p.add_argument("--cost-usd", type=float, default=0.0)
    p.add_argument("--segments-investigated", type=int, default=None)
    p.add_argument("--out", type=Path, default=None, help="Write the markdown report here (else stdout).")
    args = p.parse_args(argv)

    labels = None
    if args.labels:
        labels = _load(args.labels).get("defects", [])
    result = compare(_load(args.report_a), _load(args.report_b), labels,
                     cost_usd=args.cost_usd, segments_investigated=args.segments_investigated)
    md = render_markdown(result)
    if args.out:
        args.out.write_text(md + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(md)
    return 0 if result["all_falsifiers_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
