"""Reproducible evaluation script comparing Exact, Semantic, and Hybrid matching.

Measures Precision, Recall, F1 score, False Positives, False Negatives, and
average processing time across the labelled test dataset in
`data/evaluation/eval_dataset.json`.

Usage:
    python scripts/evaluate.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config, resolve_path
from core.exact_matcher import compare_exact
from core.risk_calculator import calculate_risk_score
from core.semantic_matcher import FaissSemanticIndex, IndexedPassage, get_default_embedder


def compute_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_evaluation(threshold: float = 31.0) -> dict[str, Any]:
    """Evaluate exact-only, semantic-only, and hybrid on identical held-out data.

    Default decision boundary `31.0` matches the configured Medium/High Risk screening threshold
    from `config.yaml` (i.e. anything above Low Risk 0-30 is flagged for review).
    """
    cfg = load_config()
    eval_path = resolve_path(cfg["paths"]["evaluation_dir"]) / "eval_dataset.json"
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))

    ref_docs = dataset["reference_corpus"]
    test_cases = dataset["test_cases"]

    passages = [
        IndexedPassage(
            chunk_id=f"{d['doc_id']}::0",
            doc_id=d["doc_id"],
            title=d["title"],
            text=d["text"],
            source_type="eval_reference",
            license="CC0",
        )
        for d in ref_docs
    ]

    embedder = get_default_embedder(cfg)
    ref_vecs = embedder.encode([p.text for p in passages])
    faiss_idx = FaissSemanticIndex()
    faiss_idx.add(ref_vecs, passages)

    y_true = [bool(tc["expected_similar"]) for tc in test_cases]
    exact_scores: list[float] = []
    sem_scores: list[float] = []
    hybrid_scores: list[float] = []

    t_exact = 0.0
    t_sem = 0.0
    t_hybrid = 0.0
    per_case: list[dict[str, Any]] = []

    for tc in test_cases:
        q = tc["text"]

        # 1. Exact alone
        t0 = time.perf_counter()
        best_exact = max(compare_exact(q, p.text, cfg=cfg).exact_score for p in passages)
        dt_exact = (time.perf_counter() - t0) * 1000.0
        t_exact += dt_exact

        # 2. Semantic alone
        t1 = time.perf_counter()
        q_vec = embedder.encode([q])
        hits = faiss_idx.search_vectors(q_vec, top_k=1)[0]
        best_sem = max(0.0, min(100.0, hits[0][1] * 100.0)) if hits else 0.0
        dt_sem = (time.perf_counter() - t1) * 1000.0
        t_sem += dt_sem

        # 3. Hybrid (same scoring formula as production app)
        t2 = time.perf_counter()
        top_doc_text = hits[0][0].text if hits else ""
        top_exact_for_hybrid = max(best_exact, compare_exact(q, top_doc_text, cfg=cfg).exact_score)
        hybrid = calculate_risk_score(best_sem, top_exact_for_hybrid, cfg=cfg)
        dt_hyb = (time.perf_counter() - t2) * 1000.0
        t_hybrid += dt_exact + dt_sem + dt_hyb

        exact_scores.append(best_exact)
        sem_scores.append(best_sem)
        hybrid_scores.append(hybrid.overall_score)

        per_case.append(
            {
                "id": tc["id"],
                "category": tc["category"],
                "expected_similar": bool(tc["expected_similar"]),
                "exact_score": round(best_exact, 1),
                "semantic_score": round(best_sem, 1),
                "hybrid_score": round(hybrid.overall_score, 1),
                "hybrid_category": hybrid.category,
                "flagged_by_exact": best_exact >= threshold,
                "flagged_by_semantic": best_sem >= threshold,
                "flagged_by_hybrid": hybrid.overall_score >= threshold,
            }
        )

    results = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset["dataset_version"],
        "synthetic_notice": dataset["synthetic_notice"],
        "model_name": cfg["semantic_matching"]["model_name"],
        "flag_threshold": threshold,
        "weights": {
            "semantic_weight": cfg["risk_scoring"]["semantic_weight"],
            "exact_weight": cfg["risk_scoring"]["exact_weight"],
        },
        "total_test_cases": len(test_cases),
        "methods": {
            "exact_only": {
                **compute_metrics(y_true, [s >= threshold for s in exact_scores]),
                "total_time_ms": round(t_exact, 2),
                "avg_time_ms": round(t_exact / max(len(test_cases), 1), 2),
            },
            "semantic_only": {
                **compute_metrics(y_true, [s >= threshold for s in sem_scores]),
                "total_time_ms": round(t_sem, 2),
                "avg_time_ms": round(t_sem / max(len(test_cases), 1), 2),
            },
            "hybrid": {
                **compute_metrics(y_true, [s >= threshold for s in hybrid_scores]),
                "total_time_ms": round(t_hybrid, 2),
                "avg_time_ms": round(t_hybrid / max(len(test_cases), 1), 2),
            },
        },
        "per_case": per_case,
    }

    out_json = resolve_path(cfg["paths"]["evaluation_dir"]) / "eval_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Also write a clean Markdown summary for academic reporting
    lines = [
        "# CopyShield AI — Research Evaluation Results",
        "",
        f"- **Dataset version:** `{results['dataset_version']}` (synthetic benchmark)",
        f"- **Embedding model:** `{results['model_name']}` (local CPU)",
        f"- **Screening threshold:** `>= {threshold}` (above Low Risk 0–30 band)",
        f"- **Hybrid weights:** `{results['weights']['semantic_weight']}` semantic / `{results['weights']['exact_weight']}` exact",
        f"- **Test cases:** {results['total_test_cases']}",
        "",
        "| Method | Precision | Recall | F1 | FP | FN | Avg Time (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in [
        ("exact_only", "Exact Matching Alone"),
        ("semantic_only", "Semantic Matching Alone"),
        ("hybrid", "Hybrid Matching"),
    ]:
        m = results["methods"][key]
        lines.append(
            f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['fp']} | {m['fn']} | {m['avg_time_ms']:.2f} |"
        )

    lines.extend(["", "## Per-Case Breakdown", "", "| ID | Category | Expected | Exact | Semantic | Hybrid | Hybrid Band |", "| --- | --- | --- | ---: | ---: | ---: | --- |"])
    for c in per_case:
        lines.append(
            f"| {c['id']} | {c['category']} | {'Similar' if c['expected_similar'] else 'Independent'} | "
            f"{c['exact_score']:.1f} | {c['semantic_score']:.1f} | {c['hybrid_score']:.1f} | {c['hybrid_category']} |"
        )

    out_md = resolve_path(cfg["paths"]["evaluation_dir"]) / "eval_results.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary["methods"], indent=2))
