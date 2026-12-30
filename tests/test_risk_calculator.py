"""Unit tests for hybrid risk scoring, thresholds, and explainability."""

from core.exact_matcher import compare_exact
from core.highlighting import build_match_highlights, explain_flagged_match, render_highlighted_html
from core.risk_calculator import calculate_risk_score, classify_risk


def test_weighted_formula_60_40():
    res = calculate_risk_score(semantic_score=80.0, exact_score=50.0)
    # 0.60 * 80 + 0.40 * 50 = 48 + 20 = 68.0
    assert abs(res.overall_score - 68.0) < 1e-6
    assert res.category == "High Risk"
    assert res.category_key == "high"
    assert res.semantic_score == 80.0
    assert res.exact_score == 50.0


def test_risk_category_boundaries():
    assert classify_risk(0)[1] == "Low Risk"
    assert classify_risk(30)[1] == "Low Risk"
    assert classify_risk(31)[1] == "Medium Risk"
    assert classify_risk(65)[1] == "Medium Risk"
    assert classify_risk(66)[1] == "High Risk"
    assert classify_risk(100)[1] == "High Risk"


def test_score_clamping():
    res = calculate_risk_score(semantic_score=140.0, exact_score=-20.0)
    assert res.semantic_score == 100.0
    assert res.exact_score == 0.0
    assert abs(res.overall_score - 60.0) < 1e-6
    assert res.category == "Medium Risk"


def test_highlighting_escapes_html_and_wraps_spans():
    raw = "A <script>alert(1)</script> copied phrase here."
    rendered = render_highlighted_html(raw, [(28, 41)], "hl-exact")
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert '<mark class="hl-exact">copied phrase</mark>' in rendered


def test_semantic_only_highlight_uses_chunk_block():
    hl = build_match_highlights(
        submitted_passage="Machines learn statistical structures from datasets.",
        reference_passage="Automated systems acquire patterns directly from empirical data.",
        matched_phrases=[],
        match_type="semantic",
    )
    assert hl["highlight_mode"] == "semantic_chunk"
    assert "hl-semantic-block" in hl["submitted_html"]
    assert "hl-semantic-block" in hl["reference_html"]


def test_explanation_mentions_phrase_or_semantic_reason():
    q = "Fair dealing allows limited copying for private research and educational study."
    r = "Under statutory rules, fair dealing allows limited copying for private research and criticism."
    exact = compare_exact(q, r)
    match_type, explanation = explain_flagged_match(
        exact_result=exact,
        semantic_score=86.5,
        overall_score=74.0,
        category_label="High Risk",
        source_type="wikipedia",
    )
    assert match_type in ("hybrid", "exact", "semantic")
    assert "High Risk" in explanation
    assert "matching phrase" in explanation.lower()
