"""Unit tests for the exact matching engine (shingles, Jaccard, LCS, phrase spans)."""

from core.exact_matcher import (
    build_shingles,
    compare_exact,
    find_matching_phrases,
    jaccard_similarity,
    longest_common_word_substring,
)


def test_shingles_and_jaccard():
    tokens_a = ["copyright", "protects", "original", "literary", "expression"]
    tokens_b = ["copyright", "protects", "original", "artistic", "expression"]
    s_a = build_shingles(tokens_a, 3)
    s_b = build_shingles(tokens_b, 3)
    assert len(s_a) == 3
    assert len(s_b) == 3
    # Only ('copyright', 'protects', 'original') overlaps out of 5 unique 3-grams
    assert abs(jaccard_similarity(s_a, s_b) - 0.2) < 1e-6


def test_identical_text_scores_100():
    text = (
        "Section 13 of the Indian Copyright Act 1957 specifies the classes of works "
        "in which copyright subsists throughout India, including original literary works."
    )
    res = compare_exact(text, text)
    assert res.exact_score == 100.0
    assert res.jaccard_scores[3] == 1.0
    assert res.jaccard_scores[5] == 1.0
    assert res.jaccard_scores[8] == 1.0
    assert len(res.matched_phrases) >= 1


def test_unrelated_text_scores_near_zero():
    q = "The monsoon season brings heavy rainfall across coastal Karnataka during June and July."
    r = "Quantum entanglement allows correlated states to persist across spatially separated particles."
    res = compare_exact(q, r)
    assert res.exact_score < 5.0
    assert res.matched_phrases == []


def test_verbatim_phrase_extraction_aligns_character_offsets():
    q = "In our study, copyright protects original expression rather than underlying ideas or facts."
    r = "Legal textbooks note that copyright protects original expression rather than underlying ideas in most nations."
    phrases = find_matching_phrases(q, r, min_words=5)
    assert len(phrases) == 1
    p = phrases[0]
    assert p.word_count >= 7
    assert q[p.query_start : p.query_end] == p.phrase
    assert r[p.ref_start : p.ref_end].lower() == p.phrase.lower()


def test_longest_common_word_substring():
    q = ["one", "two", "three", "four", "five", "six", "alpha"]
    r = ["beta", "three", "four", "five", "six", "gamma"]
    length, qs, rs = longest_common_word_substring(q, r)
    assert length == 4
    assert q[qs : qs + length] == ["three", "four", "five", "six"]
    assert r[rs : rs + length] == ["three", "four", "five", "six"]


def test_excerpt_inside_long_reference_still_scores_high():
    excerpt = (
        "Fair dealing exceptions under Section 52 permit limited reproduction for private study, "
        "academic research, criticism, review, and reporting of current events."
    )
    long_ref = (
        "Intellectual property statutes balance creator incentives with public knowledge access. "
        + excerpt
        + " Courts evaluate each claim based on context, purpose, amount copied, and market effect. "
        + "Proper attribution remains essential in scholarly publications and university coursework."
    )
    res = compare_exact(excerpt, long_ref)
    assert res.exact_score >= 55.0
    assert len(res.matched_phrases) >= 1
