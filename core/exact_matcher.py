"""Exact textual similarity engine for CopyShield AI.

Combines multi-scale word shingling (3-, 5-, and 8-grams), Jaccard similarity,
shingle containment, and word-level longest common substring (LCS) matching.
Returns reliable character spans for phrase-level highlighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.config import load_config
from core.text_preprocessor import tokenize_words, tokenize_words_with_spans


@dataclass(frozen=True)
class MatchedPhrase:
    """A reliable exact-matching phrase mapped to character offsets in both texts."""

    phrase: str
    word_count: int
    query_start: int
    query_end: int
    ref_start: int
    ref_end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": self.phrase,
            "word_count": self.word_count,
            "query_start": self.query_start,
            "query_end": self.query_end,
            "ref_start": self.ref_start,
            "ref_end": self.ref_end,
        }


@dataclass(frozen=True)
class ExactMatchResult:
    """Detailed exact-matching comparison between a submitted and reference text."""

    exact_score: float  # 0.0 to 100.0
    jaccard_scores: dict[int, float]  # n -> 0.0..1.0
    containment_scores: dict[int, float]  # n -> 0.0..1.0
    weighted_shingle_score: float  # 0.0..1.0
    lcs_word_length: int
    lcs_text: str
    lcs_normalized_score: float  # 0.0..1.0
    matched_phrases: list[MatchedPhrase] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_score": round(self.exact_score, 2),
            "jaccard_scores": {str(k): round(v, 4) for k, v in self.jaccard_scores.items()},
            "containment_scores": {str(k): round(v, 4) for k, v in self.containment_scores.items()},
            "weighted_shingle_score": round(self.weighted_shingle_score, 4),
            "lcs_word_length": self.lcs_word_length,
            "lcs_text": self.lcs_text,
            "lcs_normalized_score": round(self.lcs_normalized_score, 4),
            "matched_phrases": [p.to_dict() for p in self.matched_phrases],
        }


def build_shingles(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """Generate the set of n-word shingles from a sequence of tokens."""
    if n <= 0 or len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(set_a: set[tuple[str, ...]], set_b: set[tuple[str, ...]]) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    if intersection == 0:
        return 0.0
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def containment_similarity(query_set: set[tuple[str, ...]], ref_set: set[tuple[str, ...]]) -> float:
    """Compute directional containment |Q ∩ R| / |Q|."""
    if not query_set or not ref_set:
        return 0.0
    return len(query_set & ref_set) / len(query_set)


def longest_common_word_substring(
    query_tokens: list[str],
    ref_tokens: list[str],
) -> tuple[int, int, int]:
    """Find longest contiguous common word run using an inverted index (fast on CPU).

    Returns (length_in_words, query_start_idx, ref_start_idx).
    """
    if not query_tokens or not ref_tokens:
        return 0, 0, 0

    ref_positions: dict[str, list[int]] = {}
    for idx, tok in enumerate(ref_tokens):
        ref_positions.setdefault(tok, []).append(idx)

    best_len = 0
    best_q = 0
    best_r = 0

    q_len = len(query_tokens)
    r_len = len(ref_tokens)

    # Track active match lengths ending at (r_pos) for the previous query token
    prev_diag: dict[int, int] = {}
    for q_idx in range(q_len):
        tok = query_tokens[q_idx]
        positions = ref_positions.get(tok)
        if not positions:
            prev_diag = {}
            continue
        curr_diag: dict[int, int] = {}
        for r_idx in positions:
            length = prev_diag.get(r_idx - 1, 0) + 1
            curr_diag[r_idx] = length
            if length > best_len:
                best_len = length
                best_q = q_idx - length + 1
                best_r = r_idx - length + 1
        prev_diag = curr_diag

    # Sanity bound
    if best_len > min(q_len, r_len):
        best_len = min(q_len, r_len)
    return best_len, best_q, best_r


def find_matching_phrases(
    query_text: str,
    ref_text: str,
    min_words: int = 5,
    max_phrases: int = 12,
) -> list[MatchedPhrase]:
    """Locate reliable exact contiguous phrase matches with character spans."""
    if not query_text or not ref_text or min_words < 2:
        return []

    q_spans = tokenize_words_with_spans(query_text)
    r_spans = tokenize_words_with_spans(ref_text)
    if len(q_spans) < min_words or len(r_spans) < min_words:
        return []

    q_tokens = [s[0] for s in q_spans]
    r_tokens = [s[0] for s in r_spans]

    # Seed with min_words n-gram positions inside the reference text for speed.
    ref_seed_index: dict[tuple[str, ...], list[int]] = {}
    for r_idx in range(len(r_tokens) - min_words + 1):
        seed = tuple(r_tokens[r_idx : r_idx + min_words])
        ref_seed_index.setdefault(seed, []).append(r_idx)

    raw_matches: list[tuple[int, int, int]] = []  # (q_start, r_start, length)
    q_idx = 0
    while q_idx <= len(q_tokens) - min_words:
        seed = tuple(q_tokens[q_idx : q_idx + min_words])
        candidates = ref_seed_index.get(seed)
        if not candidates:
            q_idx += 1
            continue

        best_len = min_words
        best_r = candidates[0]
        for r_idx in candidates[:25]:  # Cap per-seed fan-out for pathological repetitive text
            length = min_words
            while (
                q_idx + length < len(q_tokens)
                and r_idx + length < len(r_tokens)
                and q_tokens[q_idx + length] == r_tokens[r_idx + length]
            ):
                length += 1
            if length > best_len:
                best_len = length
                best_r = r_idx

        raw_matches.append((q_idx, best_r, best_len))
        # Jump past matched span to avoid generating redundant overlapping sub-matches
        q_idx += best_len

    # Deduplicate/keep longest first, cap count
    raw_matches.sort(key=lambda item: (-item[2], item[0]))
    selected = raw_matches[:max_phrases]
    selected.sort(key=lambda item: item[0])

    phrases: list[MatchedPhrase] = []
    for qs, rs, length in selected:
        q_char_start = q_spans[qs][1]
        q_char_end = q_spans[qs + length - 1][2]
        r_char_start = r_spans[rs][1]
        r_char_end = r_spans[rs + length - 1][2]
        phrases.append(
            MatchedPhrase(
                phrase=query_text[q_char_start:q_char_end],
                word_count=length,
                query_start=q_char_start,
                query_end=q_char_end,
                ref_start=r_char_start,
                ref_end=r_char_end,
            )
        )
    return phrases


def compare_exact(
    query_text: str,
    ref_text: str,
    cfg: dict[str, Any] | None = None,
) -> ExactMatchResult:
    """Compare a submitted text against a reference passage using exact methods."""
    config = cfg or load_config()
    exact_cfg = config.get("exact_matching", {})

    shingle_sizes = [int(n) for n in exact_cfg.get("shingle_sizes", [3, 5, 8])]
    raw_weights = exact_cfg.get("shingle_weights", {3: 0.25, 5: 0.40, 8: 0.35})
    shingle_weights = {int(k): float(v) for k, v in raw_weights.items()}
    min_phrase_words = int(exact_cfg.get("min_phrase_match_words", 5))
    lcs_norm_words = max(1, int(exact_cfg.get("lcs_normalization_words", 20)))
    shingle_comp_w = float(exact_cfg.get("shingle_component_weight", 0.72))
    lcs_comp_w = float(exact_cfg.get("lcs_component_weight", 0.28))

    q_tokens = tokenize_words(query_text)
    r_tokens = tokenize_words(ref_text)

    if not q_tokens or not r_tokens:
        return ExactMatchResult(
            exact_score=0.0,
            jaccard_scores={n: 0.0 for n in shingle_sizes},
            containment_scores={n: 0.0 for n in shingle_sizes},
            weighted_shingle_score=0.0,
            lcs_word_length=0,
            lcs_text="",
            lcs_normalized_score=0.0,
            matched_phrases=[],
        )

    jaccard_scores: dict[int, float] = {}
    containment_scores: dict[int, float] = {}
    weighted_sum = 0.0
    weight_total = 0.0

    for n in shingle_sizes:
        q_shingles = build_shingles(q_tokens, n)
        r_shingles = build_shingles(r_tokens, n)
        if not q_shingles or not r_shingles:
            jaccard_scores[n] = 0.0
            containment_scores[n] = 0.0
            continue
        jac = jaccard_similarity(q_shingles, r_shingles)
        cont = containment_similarity(q_shingles, r_shingles)
        jaccard_scores[n] = jac
        containment_scores[n] = cont

        # Blend containment with Jaccard so verbatim excerpts inside longer references
        # retain accurate signal while symmetric overlap stays faithfully scored.
        combined_n = (0.55 * cont) + (0.45 * jac)
        w = shingle_weights.get(n, 1.0 / len(shingle_sizes))
        weighted_sum += w * combined_n
        weight_total += w

    weighted_shingle = (weighted_sum / weight_total) if weight_total > 0 else 0.0

    lcs_len, lcs_q_start, _lcs_r_start = longest_common_word_substring(q_tokens, r_tokens)
    lcs_text = " ".join(q_tokens[lcs_q_start : lcs_q_start + lcs_len]) if lcs_len >= 3 else ""
    # Normalize LCS relative to both query length and configured reference ceiling
    denom = min(max(len(q_tokens), 1), lcs_norm_words)
    lcs_norm = min(1.0, lcs_len / denom) if lcs_len >= 3 else 0.0

    raw_score = (shingle_comp_w * weighted_shingle) + (lcs_comp_w * lcs_norm)
    exact_score = max(0.0, min(100.0, raw_score * 100.0))

    # Guarantee verbatim identical token sequences score a crisp 100.0
    if q_tokens == r_tokens:
        exact_score = 100.0

    phrases = find_matching_phrases(query_text, ref_text, min_words=min_phrase_words)

    return ExactMatchResult(
        exact_score=exact_score,
        jaccard_scores=jaccard_scores,
        containment_scores=containment_scores,
        weighted_shingle_score=weighted_shingle,
        lcs_word_length=lcs_len,
        lcs_text=lcs_text,
        lcs_normalized_score=lcs_norm,
        matched_phrases=phrases,
    )
