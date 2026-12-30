"""Text normalization, tokenization, sentence splitting, and hashing utilities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import unicodedata

# Common abbreviations that should not trigger sentence splits.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "cf", "fig", "eq", "sec", "no", "vol", "pp", "al",
    "inc", "ltd", "co", "corp", "u.s", "u.k", "ph.d", "m.sc", "b.tech",
}

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.IGNORECASE)
_SOFT_HYPHEN_RE = re.compile(r"\u00ad")
_INLINE_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_LINE_BREAK_HYPHEN_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?]+[\"'\)\]]*)\s+")


@dataclass(frozen=True)
class SentenceSpan:
    """A single sentence with exact character offsets in the normalized source text."""

    index: int
    text: str
    start_char: int
    end_char: int


def normalize_whitespace(text: str) -> str:
    """Normalize Unicode, line endings, hyphenated line wraps, and whitespace."""
    if not text:
        return ""
    value = unicodedata.normalize("NFKC", text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _SOFT_HYPHEN_RE.sub("", value)
    value = _LINE_BREAK_HYPHEN_RE.sub(r"\1\2", value)

    lines = [_INLINE_WS_RE.sub(" ", line).strip() for line in value.split("\n")]
    value = "\n".join(lines)
    value = _MULTI_NL_RE.sub("\n\n", value)
    return value.strip()


def clean_text_for_matching(text: str) -> str:
    """Lowercase and normalize text to space-separated alphanumeric tokens."""
    return " ".join(tokenize_words(text))


def tokenize_words(text: str) -> list[str]:
    """Return lowercased word tokens suitable for shingling and Jaccard overlap."""
    if not text:
        return []
    return [match.group(0).lower() for match in _WORD_RE.finditer(text)]


def tokenize_words_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Return (lower_token, start_char, end_char) tuples for exact phrase highlighting."""
    if not text:
        return []
    return [(m.group(0).lower(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash of normalized matching text for deduplication."""
    canonical = clean_text_for_matching(text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_abbreviation_ending(segment: str) -> bool:
    """Return True if the text immediately before a period looks like an abbreviation."""
    stripped = segment.rstrip()
    if not stripped.endswith("."):
        return False
    # Check last whitespace-delimited token without trailing period
    last_token = stripped.split()[-1].rstrip(".").lower() if stripped.split() else ""
    if last_token in _ABBREVIATIONS:
        return True
    # Single-letter initial such as "J."
    if len(last_token) == 1 and last_token.isalpha():
        return True
    return False


def split_sentences(text: str) -> list[SentenceSpan]:
    """Split normalized text into sentences while keeping accurate character offsets."""
    normalized = text if text else ""
    if not normalized.strip():
        return []

    spans: list[SentenceSpan] = []
    # Respect explicit paragraph breaks first so headings/paragraphs never glue together.
    para_start = 0
    for para_match in re.finditer(r"[^\n]+(?:\n[^\n]+)*", normalized):
        para_text = para_match.group(0)
        base_offset = para_match.start()

        # Collapse single newlines inside a paragraph logically without altering offsets
        search_start = 0
        seg_start = 0
        for boundary in _SENTENCE_BOUNDARY_RE.finditer(para_text):
            punct_end = boundary.end(1)
            candidate = para_text[seg_start:punct_end]
            if _is_abbreviation_ending(candidate):
                continue

            next_start = boundary.end()
            # Ensure next token starts like a sentence (uppercase, digit, quote, or bracket)
            if next_start < len(para_text) and para_text[next_start].islower():
                continue

            raw_seg = para_text[seg_start:punct_end]
            left_trim = len(raw_seg) - len(raw_seg.lstrip())
            right_trim = len(raw_seg) - len(raw_seg.rstrip())
            trimmed = raw_seg.strip()
            if trimmed:
                spans.append(
                    SentenceSpan(
                        index=len(spans),
                        text=trimmed,
                        start_char=base_offset + seg_start + left_trim,
                        end_char=base_offset + punct_end - right_trim,
                    )
                )
            seg_start = next_start
            search_start = next_start

        if seg_start < len(para_text):
            tail = para_text[seg_start:]
            left_trim = len(tail) - len(tail.lstrip())
            right_trim = len(tail) - len(tail.rstrip())
            trimmed = tail.strip()
            if trimmed:
                spans.append(
                    SentenceSpan(
                        index=len(spans),
                        text=trimmed,
                        start_char=base_offset + seg_start + left_trim,
                        end_char=base_offset + len(para_text) - right_trim,
                    )
                )
        para_start = para_match.end()

    return spans
