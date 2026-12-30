"""Configurable hybrid similarity-risk scoring for CopyShield AI.

Experimental formula (loaded from config.yaml):
    Risk Score = (semantic_weight * Semantic Score) + (exact_weight * Exact Score)

Preliminary research categories (0-100 scale, NOT legal infringement probabilities):
    0-30  : Low Risk
    31-65 : Medium Risk
    66-100: High Risk

Source popularity is intentionally excluded from the risk calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.config import load_config


@dataclass(frozen=True)
class RiskScoreResult:
    """Normalized risk score with separate semantic and exact component values."""

    overall_score: float  # 0.0 .. 100.0
    category: str  # "Low Risk" | "Medium Risk" | "High Risk"
    category_key: str  # "low" | "medium" | "high"
    semantic_score: float  # 0.0 .. 100.0
    exact_score: float  # 0.0 .. 100.0
    semantic_weight: float
    exact_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_score": round(self.overall_score, 1),
            "category": self.category,
            "category_key": self.category_key,
            "semantic_score": round(self.semantic_score, 1),
            "exact_score": round(self.exact_score, 1),
            "semantic_weight": self.semantic_weight,
            "exact_weight": self.exact_weight,
        }


def clamp_score(value: float) -> float:
    """Bound score cleanly within [0, 100]."""
    return max(0.0, min(100.0, float(value)))


def classify_risk(score: float, cfg: dict[str, Any] | None = None) -> tuple[str, str]:
    """Map a 0-100 experimental risk score to (category_key, display_label)."""
    config = cfg or load_config()
    risk_cfg = config.get("risk_scoring", {})
    thresholds = risk_cfg.get("thresholds", {})
    labels = risk_cfg.get("labels", {})

    low_max = float(thresholds.get("low_max", 30))
    med_max = float(thresholds.get("medium_max", 65))

    bounded = clamp_score(score)
    rounded = round(bounded)
    if rounded <= low_max:
        return "low", str(labels.get("low", "Low Risk"))
    if rounded <= med_max:
        return "medium", str(labels.get("medium", "Medium Risk"))
    return "high", str(labels.get("high", "High Risk"))


def calculate_risk_score(
    semantic_score: float,
    exact_score: float,
    cfg: dict[str, Any] | None = None,
) -> RiskScoreResult:
    """Compute weighted hybrid similarity-risk score without popularity bias."""
    config = cfg or load_config()
    risk_cfg = config.get("risk_scoring", {})
    sem_w = float(risk_cfg.get("semantic_weight", 0.60))
    ext_w = float(risk_cfg.get("exact_weight", 0.40))

    sem_clamped = clamp_score(semantic_score)
    ext_clamped = clamp_score(exact_score)
    combined = clamp_score((sem_w * sem_clamped) + (ext_w * ext_clamped))
    category_key, category_label = classify_risk(combined, cfg=config)

    return RiskScoreResult(
        overall_score=combined,
        category=category_label,
        category_key=category_key,
        semantic_score=sem_clamped,
        exact_score=ext_clamped,
        semantic_weight=sem_w,
        exact_weight=ext_w,
    )
