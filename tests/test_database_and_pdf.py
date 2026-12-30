"""Unit tests for SQLite opt-in history, private reference isolation, and PDF generation."""

from pathlib import Path

import pytest

from core.report_generator import generate_pdf_report
from database.db import CopyShieldDB


def _sample_report() -> dict:
    return {
        "analysis_id": "test-report-001",
        "created_at": "2026-12-30T12:00:00+00:00",
        "document_label": "sample_draft.txt",
        "source_type": "txt",
        "word_count": 42,
        "char_count": 290,
        "chunk_count": 1,
        "overall_score": 71.4,
        "risk_category": "High Risk",
        "risk_category_key": "high",
        "semantic_score": 82.0,
        "exact_score": 55.5,
        "weights": {"semantic_weight": 0.6, "exact_weight": 0.4},
        "total_matches_found": 1,
        "processing_time_ms": 18.4,
        "matches": [
            {
                "rank": 1,
                "doc_id": "wiki_copyright",
                "source_title": "Copyright Law Overview",
                "source_url": "https://en.wikipedia.org/wiki/Copyright",
                "source_type": "wikipedia",
                "source_scope": "shared",
                "source_credibility": "Public Encyclopedia",
                "license": "CC BY-SA 4.0",
                "overall_score": 71.4,
                "risk_category": "High Risk",
                "semantic_score": 82.0,
                "exact_score": 55.5,
                "matched_phrases": [{"phrase": "protects original expression of ideas", "word_count": 5}],
                "submitted_passage": "Copyright protects original expression of ideas rather than concepts.",
                "reference_passage": "In law, copyright protects original expression of ideas rather than raw facts.",
                "explanation": "Rated High Risk (71.4/100). Contains 1 matching phrase(s).",
            }
        ],
        "manual_review_steps": ["Review highlighted passages and add citations."],
        "reference_stats": {
            "shared_passages_indexed": 50,
            "private_passages_searched": 0,
            "dataset_version": "seed-v1",
        },
        "model_info": {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "shingle_sizes": [3, 5, 8],
            "chunking": {"sentences_per_chunk": 3, "sentence_overlap": 1},
        },
        "disclaimer": (
            "CopyShield AI estimates content similarity risk. "
            "Similarity is not proof of copyright infringement. This tool does not provide legal advice."
        ),
    }


def test_save_report_requires_explicit_consent(tmp_path: Path):
    db = CopyShieldDB(db_path=tmp_path / "test.db")
    with pytest.raises(ValueError, match="consent"):
        db.save_report(_sample_report(), consent_given=False)
    assert db.list_reports() == []


def test_save_list_get_and_delete_report(tmp_path: Path):
    db = CopyShieldDB(db_path=tmp_path / "test.db")
    rid = db.save_report(_sample_report(), consent_given=True, include_full_text=False)
    assert rid == "test-report-001"

    rows = db.list_reports()
    assert len(rows) == 1
    assert rows[0].includes_full_text is False

    loaded = db.get_report(rid)
    assert loaded is not None
    assert "submitted_text" not in loaded

    assert db.delete_report(rid) is True
    assert db.get_report(rid) is None


def test_private_reference_isolation_between_owners(tmp_path: Path):
    db = CopyShieldDB(db_path=tmp_path / "test.db")
    inserted = db.register_reference_document(
        doc_id="priv_alice_1",
        title="Alice Draft Notes",
        source_type="private_user",
        source_credibility="Private User Reference",
        license_name="Private",
        scope="private",
        content_hash="abc123",
        word_count=20,
        chunk_count=1,
        owner_id="alice",
        passages=[("priv_alice_1::0", 0, "Alice confidential research passage about signal processing.")],
    )
    assert inserted is True
    # Duplicate hash for same owner is ignored
    assert db.register_reference_document(
        doc_id="priv_alice_2",
        title="Alice Dup",
        source_type="private_user",
        source_credibility="Private User Reference",
        license_name="Private",
        scope="private",
        content_hash="abc123",
        word_count=20,
        chunk_count=1,
        owner_id="alice",
    ) is False

    assert len(db.get_private_passages(owner_id="alice")) == 1
    assert len(db.get_private_passages(owner_id="bob")) == 0


def test_pdf_report_generation_returns_valid_pdf_bytes():
    pdf_bytes = generate_pdf_report(_sample_report(), include_full_text=False)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
