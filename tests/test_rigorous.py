"""Rigorous security, edge-case, invariant, privacy, and robustness test suite."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import random
import tempfile
import time

from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfReader
from reportlab.pdfgen import canvas
import pytest

import app as app_module
from core.chunker import chunk_text
from core.exact_matcher import compare_exact, find_matching_phrases, longest_common_word_substring
from core.highlighting import render_highlighted_html
from core.report_generator import generate_pdf_report
from core.risk_calculator import calculate_risk_score, classify_risk
from core.text_extractor import ExtractionError, extract_from_paste, extract_from_upload
from core.text_preprocessor import tokenize_words
from database.db import CopyShieldDB


# ---------------------------------------------------------------------------
# 1. Security & Adversarial Tests
# ---------------------------------------------------------------------------
def test_path_traversal_attempts_blocked():
    client = TestClient(app_module.app)
    for bad_path in (
        "/../config.yaml",
        "/../../app.py",
        "/%2e%2e/config.yaml",
        "/static/../config.yaml",
        "/api/samples/../../config.yaml",
        "/api/samples/../../../etc/passwd",
    ):
        res = client.get(bad_path)
        assert "semantic_weight" not in res.text
        assert "FastAPI(" not in res.text
        # Normalized paths may fall back to the SPA HTML shell (200) or return 404,
        # never serving backend/config files.
        assert res.status_code in (200, 400, 404)
        if res.status_code == 200:
            assert "text/html" in res.headers.get("content-type", "")


def test_xss_escaping_in_highlighting_and_pdf():
    evil = '<script>alert("xss")</script> & <img src=x onerror=alert(1)> copyright law protects expression'
    html_out = render_highlighted_html(evil, [(0, 29), (66, 90)], "hl-exact")
    assert "<script>" not in html_out
    assert "<img " not in html_out
    assert "&lt;script&gt;" in html_out
    assert "&amp;" in html_out

    report = {
        "analysis_id": "xss-test-001",
        "created_at": "2026-12-30T12:00:00+00:00",
        "document_label": '<script>alert("doc")</script> & "test"',
        "word_count": 20,
        "chunk_count": 1,
        "overall_score": 55.0,
        "risk_category": "Medium Risk",
        "risk_category_key": "medium",
        "semantic_score": 70.0,
        "exact_score": 32.5,
        "weights": {"semantic_weight": 0.6, "exact_weight": 0.4},
        "processing_time_ms": 12.0,
        "matches": [
            {
                "rank": 1,
                "source_title": 'Bad <Title> & "Quote"',
                "source_url": "https://example.com/?a=1&b=2",
                "source_credibility": "Test <Ref>",
                "overall_score": 55.0,
                "risk_category": "Medium Risk",
                "semantic_score": 70.0,
                "exact_score": 32.5,
                "matched_phrases": [{"phrase": "<b>copy</b> & paste", "word_count": 5}],
                "submitted_passage": evil,
                "reference_passage": "<b>ref</b> & <tag> copyright law protects expression",
                "explanation": "Explained with <xml> & 'quotes'.",
            }
        ],
        "manual_review_steps": ["Check <step> & confirm."],
        "reference_stats": {"shared_passages_indexed": 79, "dataset_version": "v1"},
        "model_info": {"embedding_model": "all-MiniLM-L6-v2", "shingle_sizes": [3, 5, 8], "chunking": {}},
    }
    pdf_bytes = generate_pdf_report(report, include_full_text=True, full_submitted_text=evil)
    assert pdf_bytes.startswith(b"%PDF")
    reader = PdfReader(BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1


def test_sql_injection_strings_safe(tmp_path: Path):
    db = CopyShieldDB(db_path=tmp_path / "sqli.db")
    sqli_label = "draft'; DROP TABLE saved_reports; --"
    rid = "sqli-id' OR '1'='1"
    report = {
        "analysis_id": rid,
        "created_at": "2026-12-30T12:00:00+00:00",
        "document_label": sqli_label,
        "source_type": "paste",
        "word_count": 10,
        "overall_score": 12.0,
        "risk_category": "Low Risk",
        "risk_category_key": "low",
        "semantic_score": 20.0,
        "exact_score": 0.0,
        "matches": [],
    }
    db.save_report(report, consent_given=True)
    listed = db.list_reports()
    assert len(listed) == 1
    assert listed[0].document_label == sqli_label
    assert db.get_report("' OR '1'='1") is None
    assert db.delete_report(rid) is True
    assert db.list_reports() == []


def test_corrupt_and_empty_uploads_rejected_gracefully():
    for fname, data in (
        ("empty.txt", b""),
        ("corrupt.pdf", b"%PDF-1.4 garbage corrupted bytes"),
        ("corrupt.docx", b"PK\x03\x04not a real docx zip"),
        ("script.exe", b"MZfakebinary"),
        ("noext", b"some plain text content long enough to test"),
    ):
        with pytest.raises(ExtractionError):
            extract_from_upload(fname, data)


def test_oversized_upload_returns_413():
    with pytest.raises(ExtractionError) as exc_info:
        extract_from_upload("big.txt", b"a" * (10 * 1024 * 1024 + 100))
    assert exc_info.value.status_code == 413


def test_temp_docx_file_deleted_after_extraction():
    doc = Document()
    doc.add_paragraph("Testing immediate deletion of temporary DOCX uploads for strict privacy.")
    buf = BytesIO()
    doc.save(buf)
    payload = buf.getvalue()

    tmp_dir = Path(tempfile.gettempdir())
    before = set(tmp_dir.glob("*.docx"))
    res = extract_from_upload("privacy_check.docx", payload)
    after = set(tmp_dir.glob("*.docx"))
    assert "strict privacy" in res.text
    assert after == before


def test_docx_with_tables_extracted():
    doc = Document()
    doc.add_paragraph("Header paragraph before table content.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Section 13"
    table.cell(0, 1).text = "Protected works"
    table.cell(1, 0).text = "Section 52"
    table.cell(1, 1).text = "Fair dealing exceptions"
    buf = BytesIO()
    doc.save(buf)
    res = extract_from_upload("tables.docx", buf.getvalue())
    assert "Section 13" in res.text
    assert "Fair dealing exceptions" in res.text


def test_text_length_boundaries():
    with pytest.raises(ExtractionError):
        extract_from_paste("a" * 19)
    ok_min = extract_from_paste("a" * 20)
    assert ok_min.char_count == 20
    with pytest.raises(ExtractionError):
        extract_from_paste("word " * 25000)


def test_unicode_and_multilingual_text_does_not_crash():
    sample = (
        "Copyright law — ‘expression’ vs. “idea” — covers café notes, naïve drafts, "
        "ವಿಶ್ವವಿದ್ಯಾಲಯ (Kannada), हिंदी पाठ, 日本語テスト, and symbols © ™ € ≤ ≥."
    )
    res = extract_from_paste(sample)
    chunks = chunk_text(res.text, doc_id="uni")
    assert len(chunks) >= 1
    exact = compare_exact(res.text, res.text)
    assert exact.exact_score == 100.0


# ---------------------------------------------------------------------------
# 2. Algorithmic Edge Cases & Invariants
# ---------------------------------------------------------------------------
def test_degenerate_repetitive_text_fast_and_bounded():
    t0 = time.perf_counter()
    rep_a = "the " * 500
    rep_b = "the " * 400
    res = compare_exact(rep_a, rep_b)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert 0.0 <= res.exact_score <= 100.0
    assert res.lcs_word_length <= 400


def test_exact_matcher_short_punctuation_and_empty_inputs():
    assert compare_exact("", "some reference text").exact_score == 0.0
    assert compare_exact("!!! ??? ...", "copyright law protects works").exact_score == 0.0
    assert compare_exact("two words", "two words").exact_score == 100.0
    length, _qs, _rs = longest_common_word_substring(["a"], ["b", "c"])
    assert length == 0


def test_exact_matcher_monotonicity_verbatim_to_unrelated():
    ref = (
        "Section 52 of the Indian Copyright Act outlines specific acts that do not constitute "
        "infringement, commonly described as fair dealing exceptions for private study, research, "
        "criticism, review, and reporting current events."
    )
    verbatim = ref
    light_edit = ref.replace("outlines specific acts", "lists particular rules").replace(
        "commonly described", "often called"
    )
    heavy_edit = (
        "Indian statutes include narrow permissions letting scholars quote and inspect copyrighted "
        "works during private study or news reporting."
    )
    unrelated = "Tectonic subduction zones generate deep oceanic trenches and volcanic island arcs."

    s_verb = compare_exact(verbatim, ref).exact_score
    s_light = compare_exact(light_edit, ref).exact_score
    s_heavy = compare_exact(heavy_edit, ref).exact_score
    s_unrel = compare_exact(unrelated, ref).exact_score

    assert s_verb > s_light > s_heavy >= s_unrel
    assert s_verb == 100.0
    assert s_unrel < 5.0


def test_phrase_spans_always_in_bounds_and_aligned():
    q = "Alpha beta! First copied phrase appears right here, followed by unique text, then another exact five word match ends."
    r = "Intro. First copied phrase appears right here! Noise words between. Another exact five word match ends tonight."
    phrases = find_matching_phrases(q, r, min_words=5)
    assert len(phrases) == 2
    for p in phrases:
        assert 0 <= p.query_start < p.query_end <= len(q)
        assert 0 <= p.ref_start < p.ref_end <= len(r)
        assert q[p.query_start : p.query_end] == p.phrase
        assert tokenize_words(r[p.ref_start : p.ref_end]) == tokenize_words(p.phrase)


def test_chunker_offset_round_trip_long_multi_paragraph():
    paragraphs = [
        "Dr. Sharma studied Section 13, e.g. literary works, in India. Fig. 1 summarizes court rulings. "
        "Each decision weighed expression vs. underlying facts.",
        "Second paragraph introduces neural embeddings (version 2.1). Sentences overlap by one unit. "
        "Offset integrity matters for reliable highlighting!",
        "Final paragraph checks edge spacing.\nWrapped lines stay aligned. Tests verify every span.",
    ]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, doc_id="long", sentences_per_chunk=3, sentence_overlap=1)
    assert len(chunks) >= 3
    for ch in chunks:
        assert text[ch.start_char : ch.end_char] == ch.text


def test_risk_calculator_linear_invariant_and_rounding_edges():
    rng = random.Random(42)
    for _ in range(50):
        sem = rng.uniform(0.0, 100.0)
        ext = rng.uniform(0.0, 100.0)
        res = calculate_risk_score(sem, ext)
        assert abs(res.overall_score - (0.60 * sem + 0.40 * ext)) < 1e-6
        assert 0.0 <= res.overall_score <= 100.0

    assert classify_risk(30.4)[0] == "low"
    assert classify_risk(30.6)[0] == "medium"
    assert classify_risk(65.4)[0] == "medium"
    assert classify_risk(65.6)[0] == "high"


def test_pdf_excludes_or_includes_full_text_accurately():
    secret_marker = "UNIQUE_OPT_IN_SENTENCE_987654321"
    report = {
        "analysis_id": "pdf-privacy-check",
        "created_at": "2026-12-30T12:00:00+00:00",
        "document_label": "privacy.txt",
        "word_count": 30,
        "chunk_count": 1,
        "overall_score": 10.0,
        "risk_category": "Low Risk",
        "risk_category_key": "low",
        "semantic_score": 16.7,
        "exact_score": 0.0,
        "weights": {"semantic_weight": 0.6, "exact_weight": 0.4},
        "processing_time_ms": 9.5,
        "matches": [],
        "manual_review_steps": ["Verify sources."],
        "reference_stats": {"shared_passages_indexed": 79, "dataset_version": "v1"},
        "model_info": {"embedding_model": "all-MiniLM-L6-v2", "shingle_sizes": [3, 5, 8], "chunking": {}},
    }

    pdf_without = generate_pdf_report(report, include_full_text=False, full_submitted_text=secret_marker)
    text_without = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(pdf_without)).pages)
    assert secret_marker not in text_without

    pdf_with = generate_pdf_report(report, include_full_text=True, full_submitted_text=secret_marker)
    text_with = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(pdf_with)).pages)
    assert secret_marker in text_with


# ---------------------------------------------------------------------------
# 3. Database Concurrency & Isolation
# ---------------------------------------------------------------------------
def test_sqlite_concurrent_writes_and_reads(tmp_path: Path):
    db = CopyShieldDB(db_path=tmp_path / "concurrent.db")

    def worker(i: int) -> None:
        report = {
            "analysis_id": f"conc-{i}",
            "created_at": f"2026-12-30T12:00:{i:02d}+00:00",
            "document_label": f"doc_{i}.txt",
            "source_type": "txt",
            "word_count": 100 + i,
            "overall_score": float(i * 5),
            "risk_category": "Low Risk",
            "risk_category_key": "low",
            "semantic_score": float(i * 5),
            "exact_score": 0.0,
            "matches": [],
        }
        db.save_report(report, consent_given=True)
        assert db.get_report(f"conc-{i}") is not None

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(12)))

    assert len(db.list_reports()) == 12


def test_private_references_isolated_even_with_identical_content(tmp_path: Path):
    db = CopyShieldDB(db_path=tmp_path / "iso.db")
    ok_a = db.register_reference_document(
        doc_id="a1", title="Alice Copy", source_type="private_user",
        source_credibility="Private", license_name="Private", scope="private",
        content_hash="samehash", word_count=10, chunk_count=1, owner_id="alice",
        passages=[("a1::0", 0, "Shared secret text in Alice vault.")],
    )
    ok_b = db.register_reference_document(
        doc_id="b1", title="Bob Copy", source_type="private_user",
        source_credibility="Private", license_name="Private", scope="private",
        content_hash="samehash", word_count=10, chunk_count=1, owner_id="bob",
        passages=[("b1::0", 0, "Shared secret text in Bob vault.")],
    )
    assert ok_a is True and ok_b is True
    assert db.delete_private_document("a1", owner_id="bob") is False
    assert len(db.get_private_passages("alice")) == 1
    assert len(db.get_private_passages("bob")) == 1


# ---------------------------------------------------------------------------
# 4. API Validation Edge Cases
# ---------------------------------------------------------------------------
def test_api_invalid_top_k_and_missing_resources():
    client = TestClient(app_module.app)
    assert client.get("/api/reports/nonexistent-id").status_code == 404
    assert client.delete("/api/reports/nonexistent-id").status_code == 404
    assert client.get("/api/reports/nonexistent-id/pdf").status_code == 404
    assert client.delete("/api/references/private/nonexistent-id").status_code == 404
    assert client.get("/api/samples/nonexistent").status_code == 404
