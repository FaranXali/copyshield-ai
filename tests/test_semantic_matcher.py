"""Unit tests for semantic matcher, FAISS vector storage, and analyzer orchestration.

Uses a deterministic lightweight embedder so unit tests verify vector indexing,
cosine ranking, private-reference isolation, and persistence without network downloads.
"""

from pathlib import Path

import numpy as np
import pytest

from core.analyzer import CopyShieldAnalyzer
from core.semantic_matcher import (
    FaissSemanticIndex,
    IndexedPassage,
    SemanticMatcher,
    l2_normalize,
)


class DeterministicTestEmbedder:
    """Bag-of-character/keyword deterministic 16-dim embedder for fast unit testing."""

    _KEYWORDS = [
        "copyright", "fair", "dealing", "section", "india", "literary", "expression", "idea",
        "neural", "network", "learning", "dataset", "gradient", "model", "training", "algorithm",
    ]

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            vec = np.array([low.count(kw) + 0.01 for kw in self._KEYWORDS], dtype=np.float32)
            rows.append(vec)
        return l2_normalize(np.vstack(rows))


def test_faiss_index_add_search_save_and_reload(tmp_path: Path):
    faiss = pytest.importorskip("faiss")
    assert faiss is not None

    embedder = DeterministicTestEmbedder()
    passages = [
        IndexedPassage(
            chunk_id="doc1::0",
            doc_id="doc1",
            title="Indian Copyright Act Overview",
            text="Copyright in India covers original literary expression and fair dealing under Section 52.",
            source_type="wikipedia",
            license="CC BY-SA 4.0",
        ),
        IndexedPassage(
            chunk_id="doc2::0",
            doc_id="doc2",
            title="Neural Network Training",
            text="A neural network model adjusts weights via gradient descent during dataset training.",
            source_type="admin_txt",
            license="CC0",
        ),
    ]

    index = FaissSemanticIndex()
    index.add(embedder.encode([p.text for p in passages]), passages)
    assert index.size == 2

    index.save(tmp_path, manifest={"dataset_version": "test-v1", "total_passages": 2})
    reloaded = FaissSemanticIndex.load(tmp_path)
    assert reloaded.size == 2

    q_vec = embedder.encode(["Copyright law and fair dealing in India protect literary expression."])
    hits = reloaded.search_vectors(q_vec, top_k=2)[0]
    assert hits[0][0].doc_id == "doc1"
    assert hits[0][1] > hits[1][1]


def test_analyzer_hybrid_ranks_matching_source_first_and_isolates_private_refs():
    pytest.importorskip("faiss")

    embedder = DeterministicTestEmbedder()
    shared_passages = [
        IndexedPassage(
            chunk_id="s1::0",
            doc_id="s1",
            title="Machine Learning Primer",
            text="A neural network model runs iterative gradient updates over a labeled training dataset.",
            source_type="wikipedia",
            source_credibility="Public Encyclopedia",
            license="CC BY-SA 4.0",
            scope="shared",
        ),
    ]
    idx = FaissSemanticIndex()
    idx.add(embedder.encode([p.text for p in shared_passages]), shared_passages)

    private_passages = [
        IndexedPassage(
            chunk_id="p1::0",
            doc_id="p1",
            title="Private Lecture Notes",
            text="Section 52 provides fair dealing exceptions for copyright research and private study in India.",
            source_type="private_user",
            source_credibility="Private User Reference",
            license="Private",
            scope="private",
        )
    ]

    matcher = SemanticMatcher(embedder=embedder, shared_index=idx)
    analyzer = CopyShieldAnalyzer(semantic_matcher=matcher)

    query = "Section 52 provides fair dealing exceptions for copyright research and private study in India."
    report = analyzer.analyze(query, top_k=5, extra_passages=private_passages)

    assert report["matches"][0]["doc_id"] == "p1"
    assert report["matches"][0]["source_scope"] == "private"
    assert report["exact_score"] == 100.0
    assert report["risk_category_key"] == "high"
    assert report["reference_stats"]["private_passages_searched"] == 1
