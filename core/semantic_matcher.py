"""Local semantic similarity engine using sentence-transformers and FAISS CPU.

All embedding inference runs locally on CPU with `all-MiniLM-L6-v2`.
No submitted content is ever transmitted to external AI APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from core.config import load_config, resolve_path
from core.logger import get_logger

logger = get_logger("semantic_matcher")

DEFAULT_INDEX_FILENAME = "copyshield.faiss"
DEFAULT_META_FILENAME = "metadata.json"
DEFAULT_MANIFEST_FILENAME = "manifest.json"


class EmbedderProtocol(Protocol):
    """Minimal interface allowing local models or deterministic test doubles."""

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        ...


@dataclass(frozen=True)
class IndexedPassage:
    """Metadata attached to each vector row in the FAISS index."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    url: str | None = None
    source_type: str = "local_reference"  # wikipedia | news | admin_txt | private_user | live_snippet
    source_credibility: str = "Curated Reference"
    license: str = "Unknown"
    scope: str = "shared"  # "shared" | "private"
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "url": self.url,
            "source_type": self.source_type,
            "source_credibility": self.source_credibility,
            "license": self.license,
            "scope": self.scope,
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexedPassage:
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            title=str(data["title"]),
            text=str(data["text"]),
            url=data.get("url"),
            source_type=str(data.get("source_type", "local_reference")),
            source_credibility=str(data.get("source_credibility", "Curated Reference")),
            license=str(data.get("license", "Unknown")),
            scope=str(data.get("scope", "shared")),
            content_hash=str(data.get("content_hash", "")),
        )


@dataclass(frozen=True)
class SemanticHit:
    """A single chunk-level retrieval match from FAISS."""

    query_chunk_index: int
    query_text: str
    query_start: int
    query_end: int
    passage: IndexedPassage
    cosine_similarity: float  # -1.0 .. 1.0
    semantic_score: float  # 0.0 .. 100.0


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def cosine_to_score(cosine_sim: float) -> float:
    """Convert raw cosine similarity [-1, 1] transparently to a 0-100 scale."""
    return max(0.0, min(100.0, float(cosine_sim) * 100.0))


class SentenceTransformerEmbedder:
    """Lazy-loading local SentenceTransformer wrapper optimized for CPU."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            import os
            from core.config import is_serverless

            if is_serverless():
                os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
                os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/hf_cache")
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc

            logger.info("Loading local embedding model '%s' on %s...", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info("Embedding model loaded successfully.")
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        model = self._load()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return l2_normalize(np.asarray(embeddings, dtype=np.float32))


_GLOBAL_EMBEDDER: SentenceTransformerEmbedder | None = None


def get_default_embedder(cfg: dict[str, Any] | None = None) -> SentenceTransformerEmbedder:
    """Return a shared singleton local SentenceTransformer embedder."""
    global _GLOBAL_EMBEDDER
    config = cfg or load_config()
    sem_cfg = config.get("semantic_matching", {})
    model_name = str(sem_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"))
    device = str(sem_cfg.get("device", "cpu"))

    if _GLOBAL_EMBEDDER is None or _GLOBAL_EMBEDDER.model_name != model_name:
        _GLOBAL_EMBEDDER = SentenceTransformerEmbedder(model_name=model_name, device=device)
    return _GLOBAL_EMBEDDER


class FaissSemanticIndex:
    """Wrapper over FAISS IndexFlatIP with passage metadata persistence."""

    def __init__(self, dimension: int | None = None) -> None:
        self._faiss = self._import_faiss()
        self.dimension = dimension
        self.index: Any = self._faiss.IndexFlatIP(dimension) if dimension else None
        self.passages: list[IndexedPassage] = []

    @staticmethod
    def _import_faiss() -> Any:
        try:
            import faiss  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "faiss-cpu is not installed. Run: pip install faiss-cpu"
            ) from exc
        return faiss

    @property
    def size(self) -> int:
        return len(self.passages)

    def add(self, embeddings: np.ndarray, passages: list[IndexedPassage]) -> None:
        """Add normalized vectors and corresponding metadata records."""
        if len(passages) == 0:
            return
        vecs = l2_normalize(embeddings)
        if vecs.shape[0] != len(passages):
            raise ValueError(
                f"Embedding count ({vecs.shape[0]}) does not match passage count ({len(passages)})."
            )
        dim = int(vecs.shape[1])
        if self.index is None:
            self.dimension = dim
            self.index = self._faiss.IndexFlatIP(dim)
        elif self.dimension != dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.dimension}, got {dim}.")

        self.index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        self.passages.extend(passages)

    def search_vectors(
        self,
        query_vectors: np.ndarray,
        top_k: int = 10,
    ) -> list[list[tuple[IndexedPassage, float]]]:
        """Search index for each query row vector. Returns (passage, cosine_sim) pairs."""
        if self.index is None or self.size == 0 or len(query_vectors) == 0:
            return [[] for _ in range(len(query_vectors))]

        q = l2_normalize(query_vectors)
        k = max(1, min(int(top_k), self.size))
        scores, indices = self.index.search(np.ascontiguousarray(q, dtype=np.float32), k)

        results: list[list[tuple[IndexedPassage, float]]] = []
        for row_scores, row_indices in zip(scores, indices):
            row_hits: list[tuple[IndexedPassage, float]] = []
            for sim, idx in zip(row_scores, row_indices):
                if idx < 0 or idx >= len(self.passages):
                    continue
                row_hits.append((self.passages[int(idx)], float(sim)))
            results.append(row_hits)
        return results

    def save(self, index_dir: Path, manifest: dict[str, Any] | None = None) -> None:
        """Persist FAISS index, metadata JSON, and optional provenance manifest."""
        if self.index is None:
            raise ValueError("Cannot save an empty FAISS index.")
        index_dir.mkdir(parents=True, exist_ok=True)
        index_path = index_dir / DEFAULT_INDEX_FILENAME
        meta_path = index_dir / DEFAULT_META_FILENAME

        self._faiss.write_index(self.index, str(index_path))
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump([p.to_dict() for p in self.passages], fh, ensure_ascii=False, indent=2)

        if manifest is not None:
            manifest_path = index_dir / DEFAULT_MANIFEST_FILENAME
            with manifest_path.open("w", encoding="utf-8") as fh:
                json.dump(manifest, fh, ensure_ascii=False, indent=2)

        logger.info("Saved FAISS index (%d passages) to %s", self.size, index_dir)

    @classmethod
    def load(cls, index_dir: Path) -> FaissSemanticIndex:
        """Load persisted FAISS index and metadata from disk."""
        index_path = index_dir / DEFAULT_INDEX_FILENAME
        meta_path = index_dir / DEFAULT_META_FILENAME
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Reference index not found in {index_dir}. Run: python scripts/build_index.py"
            )

        faiss = cls._import_faiss()
        raw_index = faiss.read_index(str(index_path))
        with meta_path.open("r", encoding="utf-8") as fh:
            meta_rows = json.load(fh)

        instance = cls.__new__(cls)
        instance._faiss = faiss
        instance.index = raw_index
        instance.dimension = int(raw_index.d)
        instance.passages = [IndexedPassage.from_dict(r) for r in meta_rows]
        logger.info("Loaded FAISS index (%d passages, dim=%d)", instance.size, instance.dimension)
        return instance


class SemanticMatcher:
    """High-level semantic search coordinator over shared and private references."""

    def __init__(
        self,
        embedder: EmbedderProtocol | None = None,
        shared_index: FaissSemanticIndex | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.embedder = embedder or get_default_embedder(self.cfg)
        self._shared_index = shared_index
        self._injected_index = shared_index is not None
        self._index_dir = resolve_path(self.cfg["paths"]["index_dir"])
        self._index_mtime: float = 0.0

    def get_shared_index(self, reload_if_changed: bool = True) -> FaissSemanticIndex | None:
        """Load or refresh the shared FAISS index when rebuilt on disk."""
        if self._injected_index:
            return self._shared_index

        index_path = self._index_dir / DEFAULT_INDEX_FILENAME
        if self._shared_index is not None and not reload_if_changed:
            return self._shared_index

        if not index_path.exists():
            return self._shared_index

        current_mtime = index_path.stat().st_mtime
        if self._shared_index is None or current_mtime > self._index_mtime:
            try:
                self._shared_index = FaissSemanticIndex.load(self._index_dir)
                self._index_mtime = current_mtime
            except Exception as exc:
                logger.error("Failed to load shared FAISS index: %s", exc)
                return None
        return self._shared_index

    def get_manifest(self) -> dict[str, Any]:
        """Return index provenance manifest if present."""
        manifest_path = self._index_dir / DEFAULT_MANIFEST_FILENAME
        if not manifest_path.exists():
            return {}
        try:
            with manifest_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}

    def search_chunks(
        self,
        query_chunks: list[Any],
        top_k_per_chunk: int = 12,
        extra_passages: list[IndexedPassage] | None = None,
    ) -> list[SemanticHit]:
        """Retrieve semantically similar reference chunks across shared + optional private passages."""
        if not query_chunks:
            return []

        sem_cfg = self.cfg.get("semantic_matching", {})
        batch_size = int(sem_cfg.get("batch_size", 32))
        q_texts = [c.text for c in query_chunks]
        q_vectors = self.embedder.encode(q_texts, batch_size=batch_size)

        hits: list[SemanticHit] = []

        shared_idx = self.get_shared_index()
        if shared_idx is not None and shared_idx.size > 0:
            shared_results = shared_idx.search_vectors(q_vectors, top_k=top_k_per_chunk)
            for chunk, row_hits in zip(query_chunks, shared_results):
                for passage, cos_sim in row_hits:
                    hits.append(
                        SemanticHit(
                            query_chunk_index=chunk.chunk_index,
                            query_text=chunk.text,
                            query_start=chunk.start_char,
                            query_end=chunk.end_char,
                            passage=passage,
                            cosine_similarity=cos_sim,
                            semantic_score=cosine_to_score(cos_sim),
                        )
                    )

        # Keep private user reference passages completely isolated from the shared index.
        if extra_passages:
            priv_texts = [p.text for p in extra_passages]
            priv_vectors = self.embedder.encode(priv_texts, batch_size=batch_size)
            priv_index = FaissSemanticIndex(dimension=int(priv_vectors.shape[1]))
            priv_index.add(priv_vectors, extra_passages)
            priv_results = priv_index.search_vectors(q_vectors, top_k=min(top_k_per_chunk, len(extra_passages)))
            for chunk, row_hits in zip(query_chunks, priv_results):
                for passage, cos_sim in row_hits:
                    hits.append(
                        SemanticHit(
                            query_chunk_index=chunk.chunk_index,
                            query_text=chunk.text,
                            query_start=chunk.start_char,
                            query_end=chunk.end_char,
                            passage=passage,
                            cosine_similarity=cos_sim,
                            semantic_score=cosine_to_score(cos_sim),
                        )
                    )

        return hits
