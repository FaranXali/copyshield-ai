"""Typed dataclasses representing CopyShield AI SQLite records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SavedReportSummary:
    """Lightweight summary row returned on the History page."""

    id: str
    created_at: str
    document_label: str
    source_type: str
    word_count: int
    overall_score: float
    risk_category: str
    risk_category_key: str
    semantic_score: float
    exact_score: float
    match_count: int
    includes_full_text: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "document_label": self.document_label,
            "source_type": self.source_type,
            "word_count": self.word_count,
            "overall_score": self.overall_score,
            "risk_category": self.risk_category,
            "risk_category_key": self.risk_category_key,
            "semantic_score": self.semantic_score,
            "exact_score": self.exact_score,
            "match_count": self.match_count,
            "includes_full_text": self.includes_full_text,
        }


@dataclass(frozen=True)
class ReferenceDocumentRecord:
    """Metadata for a shared or private reference document."""

    doc_id: str
    title: str
    url: str | None
    source_type: str
    source_credibility: str
    license: str
    scope: str  # "shared" | "private"
    owner_id: str
    content_hash: str
    word_count: int
    chunk_count: int
    added_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "url": self.url,
            "source_type": self.source_type,
            "source_credibility": self.source_credibility,
            "license": self.license,
            "scope": self.scope,
            "word_count": self.word_count,
            "chunk_count": self.chunk_count,
            "added_at": self.added_at,
        }
