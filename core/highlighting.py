"""Explainable highlighting and plain-language flag rationales."""

from __future__ import annotations

import html
from typing import Any

from core.exact_matcher import ExactMatchResult, MatchedPhrase


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or directly adjacent (start, end) character spans."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def render_highlighted_html(
    text: str,
    spans: list[tuple[int, int]],
    highlight_class: str = "hl-exact",
) -> str:
    """Safely HTML-escape text and wrap selected character intervals in <mark> tags."""
    if not text:
        return ""
    valid = [
        (max(0, min(s, len(text))), max(0, min(e, len(text))))
        for s, e in spans
        if e > s
    ]
    merged = _merge_intervals(valid)
    if not merged:
        return html.escape(text)

    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        parts.append(f'<mark class="{html.escape(highlight_class)}">{html.escape(text[start:end])}</mark>')
        cursor = end
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def build_match_highlights(
    submitted_passage: str,
    reference_passage: str,
    matched_phrases: list[MatchedPhrase],
    match_type: str,
) -> dict[str, str]:
    """Generate safe HTML for side-by-side comparison.

    Exact matches highlight specific shared phrases; purely semantic matches
    emphasize the passage block rather than falsely marking every word verbatim.
    """
    if matched_phrases:
        q_spans = [(p.query_start, p.query_end) for p in matched_phrases]
        r_spans = [(p.ref_start, p.ref_end) for p in matched_phrases]
        return {
            "submitted_html": render_highlighted_html(submitted_passage, q_spans, "hl-exact"),
            "reference_html": render_highlighted_html(reference_passage, r_spans, "hl-exact"),
            "highlight_mode": "exact_phrases",
        }

    if match_type in ("semantic", "hybrid"):
        return {
            "submitted_html": f'<mark class="hl-semantic-block">{html.escape(submitted_passage)}</mark>',
            "reference_html": f'<mark class="hl-semantic-block">{html.escape(reference_passage)}</mark>',
            "highlight_mode": "semantic_chunk",
        }

    return {
        "submitted_html": html.escape(submitted_passage),
        "reference_html": html.escape(reference_passage),
        "highlight_mode": "none",
    }


def explain_flagged_match(
    exact_result: ExactMatchResult,
    semantic_score: float,
    overall_score: float,
    category_label: str,
    source_type: str,
) -> tuple[str, str]:
    """Return (match_type, plain_language_explanation) for a flagged comparison."""
    has_phrases = len(exact_result.matched_phrases) > 0
    exact_score = exact_result.exact_score

    if exact_score >= 45.0 and semantic_score >= 55.0:
        match_type = "hybrid"
    elif exact_score >= 30.0 and exact_score >= semantic_score - 10.0:
        match_type = "exact"
    elif semantic_score >= 35.0:
        match_type = "semantic"
    else:
        match_type = "low_overlap"

    reasons: list[str] = []
    if has_phrases:
        longest = max(exact_result.matched_phrases, key=lambda p: p.word_count)
        reasons.append(
            f"Contains {len(exact_result.matched_phrases)} matching phrase(s) "
            f"(longest consecutive run: {longest.word_count} words)."
        )
    elif exact_result.lcs_word_length >= 3:
        reasons.append(
            f"Shares a short contiguous sequence of {exact_result.lcs_word_length} words."
        )

    if semantic_score >= 72.0:
        reasons.append(
            f"High semantic similarity ({semantic_score:.1f}/100): the meaning and structure closely align "
            "even where wording differs, suggesting possible paraphrasing or shared technical phrasing."
        )
    elif semantic_score >= 50.0:
        reasons.append(
            f"Moderate semantic similarity ({semantic_score:.1f}/100): the passages cover closely related concepts "
            "with partially overlapping meaning."
        )
    elif semantic_score >= 35.0:
        reasons.append(
            f"Limited semantic similarity ({semantic_score:.1f}/100): some topical overlap detected."
        )
    else:
        reasons.append("Minimal semantic overlap with the retrieved passage.")

    if source_type == "live_snippet":
        reasons.append("Compared against a live public search-result snippet rather than full document text.")
    elif source_type == "private_user":
        reasons.append("Matched against one of your isolated private reference documents.")

    if not has_phrases and semantic_score >= 50.0:
        reasons.append(
            "Highlighted at the passage level because similarity is semantic rather than verbatim."
        )

    summary = f"Rated {category_label} ({overall_score:.1f}/100). " + " ".join(reasons)
    return match_type, summary


def build_manual_review_steps(category_key: str) -> list[str]:
    """Provide neutral, non-legal manual-review guidance tailored to risk level."""
    base = [
        "Verify whether overlapping wording represents a properly cited quotation, standard definition, or statutory phrase.",
        "Confirm whether the reference source is public domain, openly licensed, or requires attribution/permission.",
    ]
    if category_key == "high":
        return [
            "Review every highlighted passage side by side against the cited reference source before publishing.",
            "Rewrite paraphrased sections in your own original voice and synthesis, or quote verbatim with full citation.",
            *base,
            "For commercial or high-stakes publication, consult a qualified legal professional if substantial borrowing remains.",
        ]
    if category_key == "medium":
        return [
            "Inspect the flagged passages to distinguish coincidental topic overlap from close paraphrasing.",
            "Add explicit citations where facts, structure, or phrasing drew from an external reference.",
            *base,
        ]
    return [
        "Spot-check any flagged phrase matches to confirm proper attribution where sources were consulted.",
        "Keep in mind that low similarity against the local index does not guarantee uniqueness across the entire internet.",
    ]
