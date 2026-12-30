"""Integration tests verifying FastAPI endpoints end-to-end."""

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

import app as app_module
from core.semantic_matcher import FaissSemanticIndex, IndexedPassage, SemanticMatcher, l2_normalize
from database.db import CopyShieldDB


class _StubEmbedder:
    _WORDS = ["copyright", "india", "section", "expression", "fair", "dealing", "coffee", "monsoon"]

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            rows.append(np.array([low.count(w) + 0.05 for w in self._WORDS], dtype=np.float32))
        return l2_normalize(np.vstack(rows))


def test_analyze_save_history_pdf_and_delete_flow(tmp_path: Path, monkeypatch):
    pytest.importorskip("faiss")

    test_db = CopyShieldDB(db_path=tmp_path / "integration.db")
    embedder = _StubEmbedder()
    passages = [
        IndexedPassage(
            chunk_id="ref1::0",
            doc_id="ref1",
            title="Indian Copyright Act 1957",
            text=(
                "The Copyright Act, 1957 governs copyright law in India and protects original "
                "creative expression fixed in a tangible form under Section 13."
            ),
            url="https://copyright.gov.in",
            source_type="admin_txt",
            source_credibility="Curated Reference",
            license="CC0",
        )
    ]
    idx = FaissSemanticIndex()
    idx.add(embedder.encode([p.text for p in passages]), passages)
    matcher = SemanticMatcher(embedder=embedder, shared_index=idx)

    monkeypatch.setattr(app_module, "db", test_db)
    monkeypatch.setattr(app_module, "semantic_matcher", matcher)
    monkeypatch.setattr(app_module.analyzer, "semantic_matcher", matcher)

    client = TestClient(app_module.app)

    # 1. Analyze without saving -> History must stay empty
    res = client.post(
        "/api/analyze",
        data={
            "text": (
                "The Copyright Act, 1957 governs copyright law in India and protects original "
                "creative expression fixed in a tangible form under Section 13."
            ),
            "top_k": "5",
            "save_report": "false",
        },
    )
    assert res.status_code == 200
    report = res.json()
    assert report["saved"] is False
    assert report["overall_score"] >= 70.0
    assert report["matches"][0]["source_title"] == "Indian Copyright Act 1957"
    assert client.get("/api/reports").json()["reports"] == []

    # 2. Export PDF directly without persistence
    pdf_res = client.post("/api/reports/pdf", json={"report": report, "include_full_text": False})
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF")

    # 3. Analyze WITH opt-in consent -> saved, readable, downloadable, deletable
    res_saved = client.post(
        "/api/analyze",
        data={
            "text": "Regional coffee growers wait for the monsoon season in southern hills each year.",
            "top_k": "5",
            "save_report": "true",
            "include_full_text_in_save": "false",
        },
    )
    assert res_saved.status_code == 200
    rid = res_saved.json()["analysis_id"]
    assert res_saved.json()["saved"] is True

    listing = client.get("/api/reports").json()["reports"]
    assert len(listing) == 1
    assert listing[0]["id"] == rid

    pdf_saved = client.get(f"/api/reports/{rid}/pdf")
    assert pdf_saved.status_code == 200
    assert pdf_saved.content.startswith(b"%PDF")

    del_res = client.delete(f"/api/reports/{rid}")
    assert del_res.status_code == 200
    assert client.get("/api/reports").json()["reports"] == []


def test_analyze_rejects_empty_and_unsupported_upload():
    client = TestClient(app_module.app)
    assert client.post("/api/analyze", data={}).status_code == 400
    bad_file = client.post(
        "/api/analyze",
        files={"file": ("photo.jpg", b"not-a-text-file", "image/jpeg")},
    )
    assert bad_file.status_code == 400
    assert "Unsupported file type" in bad_file.json()["detail"]
