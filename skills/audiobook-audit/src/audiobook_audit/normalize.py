"""Text normalization + sentence/paragraph segmentation.

Two normalization tiers:
- `normalize_for_compare(...)` — aggressive: lowercase, strip punctuation,
  collapse whitespace, fold curly quotes / dashes. Used ONLY for similarity
  scoring.
- `normalize_for_display(...)` — light: just unicode-fold and trim. Used
  whenever we surface text back to the human reading the report.

We keep paragraph splits on blank lines and sentence splits on `[.!?]`
followed by whitespace + capital — with an abbreviation guard.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Literal

# Curly quote / dash / ellipsis folding.
_FOLD_MAP = {
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "–": "-", "—": "-", "‐": "-", "‑": "-", "‒": "-", "―": "-",
    "…": "...",
    " ": " ",  # nbsp
}

# Conservative abbreviation list — adding more later is cheap, false splits are not.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "e.g", "i.e",
    "prof", "rev", "fr", "gen", "col", "capt", "lt", "sgt", "no", "vol",
}

# Closed-class English function words. Whisper (especially with VAD on, or at
# smaller model sizes) routinely drops or mis-hears short unstressed words like
# "of", "to", "a", "is", "it", "and". When the ONLY difference between a source
# sentence and its transcript is words from this set, the audio is almost
# certainly fine and the "defect" is a transcription artifact — not something to
# regenerate. This set is the basis for the function-word guard in detect.py.
#
# Kept deliberately to genuinely closed-class items (articles, prepositions,
# conjunctions, pronouns, auxiliaries, particles). Content words — even short
# ones like "go", "red", "dog" — are NOT here, so a dropped content word still
# trips a real finding.
FUNCTION_WORDS: frozenset[str] = frozenset({
    # articles / determiners
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "no",
    "each", "every", "all", "both", "either", "neither", "such",
    # personal / possessive pronouns
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "mine", "yours",
    "hers", "ours", "theirs",
    # prepositions
    "of", "to", "in", "on", "at", "by", "for", "with", "from", "up", "out",
    "off", "over", "under", "into", "onto", "upon", "about", "as", "than",
    "through", "between", "among", "against", "toward", "towards",
    # conjunctions / particles
    "and", "or", "but", "nor", "so", "yet", "if", "then", "else", "because",
    "though", "although", "while", "whilst", "when", "where", "which", "who",
    "whom", "whose", "that",
    # auxiliaries / copula / common contractions' expansions
    "is", "am", "are", "was", "were", "be", "been", "being", "do", "does",
    "did", "have", "has", "had", "will", "would", "shall", "should", "can",
    "could", "may", "might", "must", "not", "s", "t", "re", "ve", "ll", "d", "m",
})

WordDiffKind = Literal[
    "equal",
    "only_function_words",
    "content_word_missing",
    "reordered",
    "garbled",
]


@dataclass
class WordDiff:
    """Result of comparing a source sentence to its best transcript window.

    `content_recall` is the fraction of the source's *content* (non-function)
    words that appear somewhere in the transcript window. It is the load-bearing
    number for the function-word guard: a value near 1.0 with `kind ==
    'only_function_words'` means every content word is present and only filler
    differs — do not regenerate.
    """
    kind: WordDiffKind
    content_recall: float
    missing_content: List[str] = field(default_factory=list)
    missing_function: List[str] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)


def is_function_word(token: str) -> bool:
    return token in FUNCTION_WORDS


def word_level_diff(source_norm: str, transcript_norm: str) -> WordDiff:
    """Token-level diff of a normalized source sentence vs. a transcript window.

    Classifies the delta so the detector can tell "Whisper dropped the word
    'of'" (a transcription artifact — leave the audio alone) apart from "the
    word 'dragon' is missing" (a real defect worth a replace).
    """
    a = source_norm.split()
    b = transcript_norm.split()
    if not a:
        return WordDiff(kind="equal", content_recall=1.0)

    a_content = [t for t in a if not is_function_word(t)]
    b_set = set(b)
    present_content = [t for t in a_content if t in b_set]
    content_recall = (len(present_content) / len(a_content)) if a_content else 1.0

    missing_content: List[str] = []
    missing_function: List[str] = []
    extra: List[str] = []

    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    has_change = False
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        has_change = True
        if tag in ("delete", "replace"):
            for tok in a[i1:i2]:
                (missing_function if is_function_word(tok) else missing_content).append(tok)
        if tag in ("insert", "replace"):
            extra.extend(b[j1:j2])

    if not has_change:
        return WordDiff(kind="equal", content_recall=1.0)

    # Same multiset of tokens, only order changed → reordering (Whisper segment
    # boundaries), not a content defect.
    if sorted(a) == sorted(b):
        return WordDiff(
            kind="reordered", content_recall=content_recall,
            missing_content=missing_content, missing_function=missing_function,
            extra=extra,
        )

    # Every source-side token that changed is a function word, AND no content
    # word is actually absent from the window → filler-only difference.
    if not missing_content and content_recall >= 0.999:
        return WordDiff(
            kind="only_function_words", content_recall=content_recall,
            missing_function=missing_function, extra=extra,
        )

    if missing_content or content_recall < 1.0:
        return WordDiff(
            kind="content_word_missing", content_recall=content_recall,
            missing_content=missing_content, missing_function=missing_function,
            extra=extra,
        )

    return WordDiff(
        kind="garbled", content_recall=content_recall,
        missing_content=missing_content, missing_function=missing_function,
        extra=extra,
    )

_PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")


def _fold_chars(text: str) -> str:
    return "".join(_FOLD_MAP.get(c, c) for c in text)


def normalize_for_display(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _fold_chars(text)
    return text.strip()


# ---------------------------------------------------------------------------
# Pronunciation reverse-substitution (compare stage only)
#
# The chunk source text fed to TTS contains pronunciation RESPELLINGS ("DAH-si",
# "AM-rik", "AIR-ick", "van-THAM-puhr") so Speechify says the names correctly.
# But Whisper transcribes the *spoken* audio in natural spelling ("Dossi",
# "Amrik", ...), so comparing the respelled source against the transcript flags
# every respelled name as missing/mangled — a guaranteed false positive.
#
# Fix: at COMPARE time only, reverse the table (replacement → original) on the
# source so similarity is scored against the natural spelling the audio actually
# conveys. This changes ONLY the name tokens, so a genuine co-located failure
# (a real missing word in the same sentence) still trips. The reported
# source_text (`SourceUnit.text`) keeps the respelling, so any repair regenerates
# with correct pronunciation.
# ---------------------------------------------------------------------------

def compile_reverse_pronunciation(pairs: List["tuple[str, str]"]) -> List["tuple"]:
    """pairs = [(replacement, original), ...] → compiled [(regex, original)].

    Longest replacement first so a multi-word respelling matches before any
    substring of it. Possessive `'s` is preserved (the lookahead allows it)."""
    compiled = []
    for repl, orig in sorted((p for p in pairs if p and p[0]), key=lambda p: -len(p[0])):
        pat = re.compile(r"(?<![\w-])" + re.escape(repl) + r"(?![\w-])", re.IGNORECASE)
        compiled.append((pat, orig))
    return compiled


def _apply_reverse(text: str, compiled_reverse) -> str:
    for pat, orig in compiled_reverse:
        text = pat.sub(orig, text)
    return text


def normalize_for_compare(text: str, compiled_reverse=None) -> str:
    text = normalize_for_display(text)
    if compiled_reverse:
        # Reverse respellings before lowercasing/punct-stripping so the hyphenated
        # respelled tokens ("DAH-si") still match the table entries.
        text = _apply_reverse(text, compiled_reverse)
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


_MD_ROW_RE = re.compile(r"(?<!\\)\|")


def load_pronunciation_reverse(guide_path) -> List["tuple[str, str]"]:
    """Parse a Markdown pronunciation guide's `| Original | Replacement |` table.

    Returns [(replacement, original), ...] — the reverse map for compare-time
    normalization. Returns [] if the file is missing or has no such table."""
    from pathlib import Path
    p = Path(guide_path)
    if not p.exists():
        return []
    pairs: List["tuple[str, str]"] = []
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []

    def cells(row: str) -> List[str]:
        row = row.strip()
        if row.startswith("|"):
            row = row[1:]
        if row.endswith("|"):
            row = row[:-1]
        return [c.strip().strip("*").strip() for c in _MD_ROW_RE.split(row)]

    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            header = [c.lower() for c in cells(lines[i])]
            if "original" in header and "replacement" in header:
                oi, ri = header.index("original"), header.index("replacement")
                i += 2  # skip header + separator
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    c = cells(lines[i])
                    if len(c) > max(oi, ri) and c[oi] and c[ri]:
                        pairs.append((c[ri], c[oi]))  # (replacement, original)
                    i += 1
                continue
        i += 1
    return pairs


def split_paragraphs(text: str) -> List[str]:
    text = normalize_for_display(text)
    paras = [p.strip() for p in _PARA_SPLIT_RE.split(text) if p.strip()]
    return paras


def _looks_like_abbrev(prev_token: str) -> bool:
    tok = prev_token.rstrip(".").lower()
    return tok in _ABBREVIATIONS


def split_sentences(text: str) -> List[str]:
    """Best-effort sentence split with an abbreviation guard."""
    text = normalize_for_display(text)
    if not text:
        return []
    candidates = _SENT_SPLIT_RE.split(text)
    out: List[str] = []
    buf = ""
    for piece in candidates:
        piece = piece.strip()
        if not piece:
            continue
        if buf:
            last_token = buf.split()[-1]
            if _looks_like_abbrev(last_token):
                buf = f"{buf} {piece}"
                continue
            out.append(buf)
            buf = piece
        else:
            buf = piece
    if buf:
        out.append(buf)
    return out


@dataclass
class SourceUnit:
    """A source sentence with paragraph index + char offsets so we can map
    issues back to the original location after analysis."""
    sent_index: int
    para_index: int
    text: str           # display form
    norm: str           # comparison form
    para_text: str      # the full paragraph this sentence belongs to (display)
    sent_in_para: int   # index of this sentence within its paragraph


def build_source_units(source_text: str, compiled_reverse=None) -> List[SourceUnit]:
    units: List[SourceUnit] = []
    paragraphs = split_paragraphs(source_text)
    sent_index = 0
    for p_idx, para in enumerate(paragraphs):
        sents = split_sentences(para) or [para]
        for s_in_p, sent in enumerate(sents):
            units.append(
                SourceUnit(
                    sent_index=sent_index,
                    para_index=p_idx,
                    text=sent,  # respelled display form (drives reported source_text + repair)
                    norm=normalize_for_compare(sent, compiled_reverse),  # natural spelling for scoring
                    para_text=para,
                    sent_in_para=s_in_p,
                )
            )
            sent_index += 1
    return units
