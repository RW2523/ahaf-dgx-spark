"""Hallucination Risk Score, Eq. (8), and the risk bands of Table VI."""
from __future__ import annotations

from .records import HRSComponents, RiskLevel

# Design weights of Eq. (8). Provisional until calibrated for a domain (Section V-E-2).
DEFAULT_WEIGHTS = {"G": 0.40, "F": 0.30, "Q": 0.20, "C": 0.10}

# Table VI band limits (inclusive upper bounds on a 0-100 scale).
DEFAULT_BANDS = [
    (20.0, RiskLevel.LOW),
    (40.0, RiskLevel.MODERATE),
    (60.0, RiskLevel.HIGH),
    (80.0, RiskLevel.CRITICAL),
    (100.0, RiskLevel.UNACCEPTABLE),
]


def hrs(c: HRSComponents, weights: dict[str, float] = DEFAULT_WEIGHTS) -> float:
    """HRS = 0.40 G + 0.30 F + 0.20 Q + 0.10 C   (Eq. 8)."""
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("HRS weights must sum to one")
    for name in ("G", "F", "Q", "C"):
        v = getattr(c, name)
        if not 0.0 <= v <= 100.0:
            raise ValueError(f"component {name}={v} outside [0, 100]")
    return round(weights["G"] * c.G + weights["F"] * c.F + weights["Q"] * c.Q + weights["C"] * c.C, 6)


def risk_level(score: float, bands=DEFAULT_BANDS) -> RiskLevel:
    """Map an HRS value to its Table VI band. Scores between integer limits (e.g. 20.4) fall in the higher band."""
    if not 0.0 <= score <= 100.0:
        raise ValueError(f"HRS {score} outside [0, 100]")
    for upper, level in bands:
        if score <= upper:
            return level
    return bands[-1][1]
