"""SQLite database access layer for CopyShield AI.

Enforces privacy separation:
- Saved reports are inserted ONLY when the user explicitly consents.
- Submitted full text is NOT stored unless explicitly requested.
- Private user references are tagged with scope='private' and owner_id.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from core.config import is_serverless, load_config, resolve_path
from core.logger import get_logger
from database.models import ReferenceDocumentRecord, SavedReportSummary

logger = get_logger("database")

DEFAULT_LOCAL_OWNER = "local_user"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS saved_reports (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local_user',
    created_at TEXT NOT NULL,
    document_label TEXT NOT NULL,
    source_type TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    overall_score REAL NOT NULL,
    risk_category TEXT NOT NULL,
    risk_category_key TEXT NOT NULL,
    semantic_score REAL NOT NULL,
    exact_score REAL NOT NULL,
    match_count INTEGER NOT NULL,
    consent_given INTEGER NOT NULL CHECK (consent_given = 1),
    includes_full_text INTEGER NOT NULL DEFAULT 0,
    submitted_text TEXT,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_saved_reports_owner_date
    ON saved_reports (owner_id, created_at DESC);

CREATE TABLE IF NOT EXISTS reference_documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT,
    source_type TEXT NOT NULL,
    source_credibility TEXT NOT NULL,
    license TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('shared', 'private')),
    owner_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    added_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_ref_docs_scope_hash
    ON reference_documents (scope, owner_id, content_hash);

CREATE TABLE IF NOT EXISTS private_passages (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES reference_documents (doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_private_passages_owner
    ON private_passages (owner_id);
"""


class CopyShieldDB:
    """Thread-safe lightweight SQLite wrapper (single-file local database)."""

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            if is_serverless():
                db_path = Path("/tmp/copyshield.db")
            else:
                cfg = load_config()
                db_path = resolve_path(cfg["paths"]["database_path"])
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Saved Reports (Opt-In Only)
    # ------------------------------------------------------------------
    def save_report(
        self,
        report: dict[str, Any],
        consent_given: bool,
        include_full_text: bool = False,
        submitted_text: str | None = None,
        owner_id: str = DEFAULT_LOCAL_OWNER,
    ) -> str:
        """Persist a report only when explicit consent is True."""
        if not consent_given:
            raise ValueError("Cannot save report without explicit user consent.")

        report_id = str(report["analysis_id"])
        stored_text = submitted_text if include_full_text else None
        payload = json.dumps(report, ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO saved_reports (
                    id, owner_id, created_at, document_label, source_type,
                    word_count, overall_score, risk_category, risk_category_key,
                    semantic_score, exact_score, match_count, consent_given,
                    includes_full_text, submitted_text, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    owner_id,
                    str(report["created_at"]),
                    str(report.get("document_label", "Submitted text")),
                    str(report.get("source_type", "paste")),
                    int(report.get("word_count", 0)),
                    float(report.get("overall_score", 0.0)),
                    str(report.get("risk_category", "Low Risk")),
                    str(report.get("risk_category_key", "low")),
                    float(report.get("semantic_score", 0.0)),
                    float(report.get("exact_score", 0.0)),
                    int(report.get("total_matches_found", len(report.get("matches", [])))),
                    1,
                    1 if (include_full_text and stored_text) else 0,
                    stored_text,
                    payload,
                ),
            )
        logger.info("Saved report %s for owner=%s (full_text=%s)", report_id, owner_id, bool(stored_text))
        return report_id

    def list_reports(self, owner_id: str = DEFAULT_LOCAL_OWNER) -> list[SavedReportSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, document_label, source_type, word_count,
                       overall_score, risk_category, risk_category_key,
                       semantic_score, exact_score, match_count, includes_full_text
                FROM saved_reports
                WHERE owner_id = ?
                ORDER BY created_at DESC
                """,
                (owner_id,),
            ).fetchall()
        return [
            SavedReportSummary(
                id=row["id"],
                created_at=row["created_at"],
                document_label=row["document_label"],
                source_type=row["source_type"],
                word_count=int(row["word_count"]),
                overall_score=float(row["overall_score"]),
                risk_category=row["risk_category"],
                risk_category_key=row["risk_category_key"],
                semantic_score=float(row["semantic_score"]),
                exact_score=float(row["exact_score"]),
                match_count=int(row["match_count"]),
                includes_full_text=bool(row["includes_full_text"]),
            )
            for row in rows
        ]

    def get_report(self, report_id: str, owner_id: str = DEFAULT_LOCAL_OWNER) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT report_json, includes_full_text, submitted_text
                FROM saved_reports
                WHERE id = ? AND owner_id = ?
                """,
                (report_id, owner_id),
            ).fetchone()
        if not row:
            return None
        data = json.loads(row["report_json"])
        data["saved"] = True
        data["includes_full_text"] = bool(row["includes_full_text"])
        if row["includes_full_text"] and row["submitted_text"]:
            data["submitted_text"] = row["submitted_text"]
        return data

    def delete_report(self, report_id: str, owner_id: str = DEFAULT_LOCAL_OWNER) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM saved_reports WHERE id = ? AND owner_id = ?",
                (report_id, owner_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Reference Library Metadata & Isolated Private Documents
    # ------------------------------------------------------------------
    def register_reference_document(
        self,
        doc_id: str,
        title: str,
        source_type: str,
        source_credibility: str,
        license_name: str,
        scope: str,
        content_hash: str,
        word_count: int,
        chunk_count: int,
        url: str | None = None,
        owner_id: str = "shared",
        passages: list[tuple[str, int, str]] | None = None,
    ) -> bool:
        """Insert a reference document if not already present (deduplicated by hash).

        Returns True if newly inserted, False if duplicate.
        """
        if scope not in ("shared", "private"):
            raise ValueError("scope must be 'shared' or 'private'")
        now_iso = datetime.now(timezone.utc).isoformat()
        effective_owner = "shared" if scope == "shared" else owner_id

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO reference_documents (
                        doc_id, title, url, source_type, source_credibility,
                        license, scope, owner_id, content_hash, word_count,
                        chunk_count, added_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        title,
                        url,
                        source_type,
                        source_credibility,
                        license_name,
                        scope,
                        effective_owner,
                        content_hash,
                        word_count,
                        chunk_count,
                        now_iso,
                    ),
                )
                if scope == "private" and passages:
                    conn.executemany(
                        """
                        INSERT INTO private_passages (chunk_id, doc_id, owner_id, chunk_index, text)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        [(cid, doc_id, effective_owner, cidx, text) for cid, cidx, text in passages],
                    )
            return True
        except sqlite3.IntegrityError:
            return False

    def list_reference_documents(
        self,
        scope: str,
        owner_id: str = DEFAULT_LOCAL_OWNER,
    ) -> list[ReferenceDocumentRecord]:
        effective_owner = "shared" if scope == "shared" else owner_id
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM reference_documents
                WHERE scope = ? AND owner_id = ?
                ORDER BY added_at DESC
                """,
                (scope, effective_owner),
            ).fetchall()
        return [
            ReferenceDocumentRecord(
                doc_id=row["doc_id"],
                title=row["title"],
                url=row["url"],
                source_type=row["source_type"],
                source_credibility=row["source_credibility"],
                license=row["license"],
                scope=row["scope"],
                owner_id=row["owner_id"],
                content_hash=row["content_hash"],
                word_count=int(row["word_count"]),
                chunk_count=int(row["chunk_count"]),
                added_at=row["added_at"],
            )
            for row in rows
        ]

    def get_private_passages(self, owner_id: str = DEFAULT_LOCAL_OWNER) -> list[dict[str, Any]]:
        """Fetch private passage chunks belonging strictly to the given owner."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.chunk_id, p.doc_id, p.text, d.title, d.url,
                       d.source_type, d.source_credibility, d.license, d.content_hash
                FROM private_passages p
                JOIN reference_documents d ON d.doc_id = p.doc_id
                WHERE d.scope = 'private' AND p.owner_id = ? AND d.owner_id = ?
                ORDER BY d.added_at DESC, p.chunk_index ASC
                """,
                (owner_id, owner_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_private_document(self, doc_id: str, owner_id: str = DEFAULT_LOCAL_OWNER) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM reference_documents
                WHERE doc_id = ? AND scope = 'private' AND owner_id = ?
                """,
                (doc_id, owner_id),
            )
            return cur.rowcount > 0

    def replace_shared_manifest_docs(self, docs: list[dict[str, Any]]) -> None:
        """Synchronize shared reference document table when build_index.py runs."""
        with self._connect() as conn:
            conn.execute("DELETE FROM reference_documents WHERE scope = 'shared'")
            now_iso = datetime.now(timezone.utc).isoformat()
            for d in docs:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO reference_documents (
                        doc_id, title, url, source_type, source_credibility,
                        license, scope, owner_id, content_hash, word_count,
                        chunk_count, added_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'shared', 'shared', ?, ?, ?, ?)
                    """,
                    (
                        d["doc_id"],
                        d["title"],
                        d.get("url"),
                        d.get("source_type", "local_reference"),
                        d.get("source_credibility", "Curated Reference"),
                        d.get("license", "Unknown"),
                        d.get("content_hash", d["doc_id"]),
                        int(d.get("word_count", 0)),
                        int(d.get("chunk_count", 0)),
                        d.get("added_at", now_iso),
                    ),
                )
