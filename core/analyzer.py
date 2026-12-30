"""Hybrid document similarity analyzer orchestrating all CopyShield AI engines."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any
import uuid

from core.chunker import chunk_text
from core.config import load_config
from core.exact_matcher import compare_exact
from core.highlighting import (
    build_manual_review_steps,
    build_match_highlights,
    explain_flagged_match,
)
from core.logger import get_logger
from core.risk_calculator import calculate_risk_score
from core.semantic_matcher import IndexedPassage, SemanticMatcher

logger = get_logger("analyzer")


def _aggregate_doc_exact_score(
    chunk_scores: list[float],
    whole_doc_best: float,
) -> float:
    """Aggregate exact score cleanly from matched passages."""
    if not chunk_scores:
        return whole_doc_best
    return max(max(chunk_scores), whole_doc_best)


def _aggregate_doc_semantic_score(best_chunk_scores: list[float]) -> float:
    """Aggregate document semantic similarity from per-chunk peak matches.

    For single-chunk inputs, returns that chunk's score directly. For multi-chunk
    inputs, blends peak chunk similarity with mean top-chunk similarity so one
    copied paragraph isn't hidden while broad topical alignment is also captured.
    """
    if not best_chunk_scores:
        return 0.0
    if len(best_chunk_scores) == 1:
        return best_chunk_scores[0]
    peak = max(best_chunk_scores)
    mean_top = sum(sorted(best_chunk_scores, reverse=True)[: min(3, len(best_chunk_scores))]) / min(3, len(best_chunk_scores))
    return (0.60 * peak) + (0.40 * mean_top)


class CopyShieldAnalyzer:
    """Runs chunking, exact matching, semantic FAISS retrieval, and explainable scoring."""

    def __init__(
        self,
        semantic_matcher: SemanticMatcher | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.semantic_matcher = semantic_matcher or SemanticMatcher(cfg=self.cfg)

    def analyze(
        self,
        text: str,
        top_k: int | None = None,
        extra_passages: list[IndexedPassage] | None = None,
        live_passages: list[IndexedPassage] | None = None,
        document_label: str = "Submitted text",
        source_type: str = "paste",
    ) -> dict[str, Any]:
        """Execute full local hybrid similarity analysis and return a JSON-serializable report."""
        t0 = time.perf_counter()
        sem_cfg = self.cfg.get("semantic_matching", {})
        default_k = int(sem_cfg.get("default_top_k", 5))
        max_k = int(sem_cfg.get("max_top_k", 10))
        effective_k = max(1, min(int(top_k if top_k is not None else default_k), max_k))
        relevance_floor = float(sem_cfg.get("relevance_threshold", 0.35)) * 100.0

        chunks = chunk_text(text, doc_id="query", cfg=self.cfg)
        combined_extras: list[IndexedPassage] = []
        if extra_passages:
            combined_extras.extend(extra_passages)
        if live_passages:
            combined_extras.extend(live_passages)

        # Retrieve top semantic candidate passages per chunk
        candidate_mult = int(sem_cfg.get("candidate_multiplier", 8))
        raw_hits = self.semantic_matcher.search_chunks(
            chunks,
            top_k_per_chunk=max(effective_k * 2, candidate_mult),
            extra_passages=combined_extras if combined_extras else None,
        )

        # Keep the strongest passage pair for each distinct reference document
        best_by_doc: dict[str, dict[str, Any]] = {}
        chunk_peak_semantic: dict[int, float] = {}
        chunk_peak_exact: dict[int, float] = {}

        for hit in raw_hits:
            exact_res = compare_exact(hit.query_text, hit.passage.text, cfg=self.cfg)
            risk_res = calculate_risk_score(hit.semantic_score, exact_res.exact_score, cfg=self.cfg)

            cidx = hit.query_chunk_index
            chunk_peak_semantic[cidx] = max(chunk_peak_semantic.get(cidx, 0.0), hit.semantic_score)
            chunk_peak_exact[cidx] = max(chunk_peak_exact.get(cidx, 0.0), exact_res.exact_score)

            doc_id = hit.passage.doc_id
            prev = best_by_doc.get(doc_id)
            if prev is None or risk_res.overall_score > prev["risk"].overall_score:
                best_by_doc[doc_id] = {
                    "hit": hit,
                    "exact": exact_res,
                    "risk": risk_res,
                }

        # Supplement with exact scan across shared index passages only when index is small
        # so verbatim short phrases are never missed even if embeddings are slightly diluted.
        shared_idx = self.semantic_matcher.get_shared_index()
        candidate_pool: list[IndexedPassage] = []
        if shared_idx is not None and 0 < shared_idx.size <= 1200:
            candidate_pool.extend(shared_idx.passages)
        candidate_pool.extend(combined_extras)

        if candidate_pool and chunks:
            for passage in candidate_pool:
                if passage.doc_id in best_by_doc and best_by_doc[passage.doc_id]["exact"].exact_score >= 99.0:
                    continue
                for chunk in chunks:
                    # Fast 3-word prefilter to keep CPU overhead negligible
                    ex = compare_exact(chunk.text, passage.text, cfg=self.cfg)
                    if ex.exact_score < 20.0:
                        continue
                    prev = best_by_doc.get(passage.doc_id)
                    if prev is not None and ex.exact_score <= prev["exact"].exact_score:
                        continue
                    # Re-use existing semantic score if this doc was retrieved, else conservative 0.0
                    sem_s = prev["hit"].semantic_score if prev is not None else 0.0
                    risk_res = calculate_risk_score(sem_s, ex.exact_score, cfg=self.cfg)
                    if prev is None or risk_res.overall_score > prev["risk"].overall_score:
                        from core.semantic_matcher import SemanticHit
                        synth_hit = SemanticHit(
                            query_chunk_index=chunk.chunk_index,
                            query_text=chunk.text,
                            query_start=chunk.start_char,
                            query_end=chunk.end_char,
                            passage=passage,
                            cosine_similarity=sem_s / 100.0,
                            semantic_score=sem_s,
                        )
                        best_by_doc[passage.doc_id] = {
                            "hit": synth_hit,
                            "exact": ex,
                            "risk": risk_res,
                        }
                        chunk_peak_exact[chunk.chunk_index] = max(
                            chunk_peak_exact.get(chunk.chunk_index, 0.0), ex.exact_score
                        )

        # Rank sources by hybrid risk score descending
        ranked = sorted(
            best_by_doc.values(),
            key=lambda item: (item["risk"].overall_score, item["exact"].exact_score, item["hit"].semantic_score),
            reverse=True,
        )

        # Build explainable match cards
        matches: list[dict[str, Any]] = []
        for rank_idx, item in enumerate(ranked[:effective_k], start=1):
            hit = item["hit"]
            exact_res = item["exact"]
            risk_res = item["risk"]
            passage = hit.passage

            match_type, explanation = explain_flagged_match(
                exact_result=exact_res,
                semantic_score=hit.semantic_score,
                overall_score=risk_res.overall_score,
                category_label=risk_res.category,
                source_type=passage.source_type,
            )
            hl = build_match_highlights(
                submitted_passage=hit.query_text,
                reference_passage=passage.text,
                matched_phrases=exact_res.matched_phrases,
                match_type=match_type,
            )

            is_relevant = (
                hit.semantic_score >= relevance_floor
                or exact_res.exact_score >= 15.0
                or len(exact_res.matched_phrases) > 0
            )

            matches.append(
                {
                    "rank": rank_idx,
                    "doc_id": passage.doc_id,
                    "source_title": passage.title,
                    "source_url": passage.url,
                    "source_type": passage.source_type,
                    "source_scope": passage.scope,
                    "source_credibility": passage.source_credibility,
                    "license": passage.license,
                    "overall_score": round(risk_res.overall_score, 1),
                    "risk_category": risk_res.category,
                    "risk_category_key": risk_res.category_key,
                    "semantic_score": round(hit.semantic_score, 1),
                    "exact_score": round(exact_res.exact_score, 1),
                    "cosine_similarity": round(hit.cosine_similarity, 4),
                    "jaccard_scores": {str(k): round(v, 4) for k, v in exact_res.jaccard_scores.items()},
                    "containment_scores": {str(k): round(v, 4) for k, v in exact_res.containment_scores.items()},
                    "lcs_word_length": exact_res.lcs_word_length,
                    "lcs_text": exact_res.lcs_text,
                    "matched_phrases": [p.to_dict() for p in exact_res.matched_phrases],
                    "submitted_passage": hit.query_text,
                    "reference_passage": passage.text,
                    "submitted_html": hl["submitted_html"],
                    "reference_html": hl["reference_html"],
                    "highlight_mode": hl["highlight_mode"],
                    "match_type": match_type,
                    "is_relevant": is_relevant,
                    "explanation": explanation,
                }
            )

        # Compute overall document scores
        if ranked:
            top_sem = _aggregate_doc_semantic_score(list(chunk_peak_semantic.values()))
            top_ext = _aggregate_doc_exact_score(
                list(chunk_peak_exact.values()),
                ranked[0]["exact"].exact_score,
            )
            overall = calculate_risk_score(top_sem, top_ext, cfg=self.cfg)
        else:
            overall = calculate_risk_score(0.0, 0.0, cfg=self.cfg)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        manifest = self.semantic_matcher.get_manifest()
        shared_count = shared_idx.size if shared_idx is not None else 0

        return {
            "analysis_id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "document_label": document_label,
            "source_type": source_type,
            "word_count": len(text.split()),
            "char_count": len(text),
            "chunk_count": len(chunks),
            "overall_score": round(overall.overall_score, 1),
            "risk_category": overall.category,
            "risk_category_key": overall.category_key,
            "semantic_score": round(overall.semantic_score, 1),
            "exact_score": round(overall.exact_score, 1),
            "weights": {
                "semantic_weight": overall.semantic_weight,
                "exact_weight": overall.exact_weight,
            },
            "thresholds": self.cfg["risk_scoring"]["thresholds"],
            "top_k_requested": effective_k,
            "total_matches_found": len(matches),
            "matches": matches,
            "manual_review_steps": build_manual_review_steps(overall.category_key),
            "processing_time_ms": elapsed_ms,
            "reference_stats": {
                "shared_passages_indexed": shared_count,
                "private_passages_searched": len(extra_passages) if extra_passages else 0,
                "live_snippets_searched": len(live_passages) if live_passages else 0,
                "dataset_version": manifest.get("dataset_version", "unindexed"),
                "sources_summary": manifest.get("sources_summary", []),
            },
            "model_info": {
                "embedding_model": self.cfg["semantic_matching"]["model_name"],
                "inference_mode": "local_cpu",
                "shingle_sizes": self.cfg["exact_matching"]["shingle_sizes"],
                "chunking": self.cfg["chunking"],
            },
            "disclaimer": self.cfg["app"]["disclaimer"],
        }
