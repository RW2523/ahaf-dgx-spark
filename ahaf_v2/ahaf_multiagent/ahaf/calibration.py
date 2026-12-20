"""HRS calibration, Section V-E-2 of the paper.

Step 2: estimate the Eq. (8) weights by a logistic regression of the release decision (here: the label
"unacceptable") on G, F, Q and C, constrained to be non-negative and rescaled to sum to one.
Step 3: set the Table VI band limits on held-out outputs so that each band meets a stated target rate of
unacceptable outputs (default: Low <= 1%, Moderate <= 5%, High <= 20%, Critical <= 50%).

Calibration also repairs a design problem of the default bands: with claim-level G and F the default HRS cannot
exceed 70 (test_hrs.py), and with a response-level detector only F it cannot exceed 30, so fixed limits of
20/40/60/80 leave bands empty. Calibrated limits are placed where the scores actually fall.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .records import RiskLevel

COMPONENTS = ("G", "F", "Q", "C")
DEFAULT_TARGETS = {RiskLevel.LOW: 0.01, RiskLevel.MODERATE: 0.05, RiskLevel.HIGH: 0.20, RiskLevel.CRITICAL: 0.50}


@dataclass
class WeightFit:
    weights: dict
    intercept: float
    raw_coefficients: dict
    n: int
    positives: int


def fit_weights(X: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> WeightFit:
    """Non-negative logistic regression of y (1 = unacceptable) on components X (n x 4, scale 0-100)."""
    X = np.asarray(X, float) / 100.0
    y = np.asarray(y, float)
    if X.ndim != 2 or X.shape[1] != 4 or len(X) != len(y):
        raise ValueError("X must be n x 4 (G, F, Q, C) and match y")
    if y.min() == y.max():
        raise ValueError("calibration needs both acceptable and unacceptable outputs")

    def loss(p):
        w, b = p[:4], p[4]
        z = X @ w + b
        return np.mean(np.logaddexp(0, z) - y * z) + l2 * np.sum(w ** 2)

    def grad(p):
        w, b = p[:4], p[4]
        z = X @ w + b
        r = 1 / (1 + np.exp(-z)) - y
        return np.concatenate([X.T @ r / len(y) + 2 * l2 * w, [r.mean()]])

    res = minimize(loss, np.zeros(5), jac=grad, method="L-BFGS-B",
                   bounds=[(0, None)] * 4 + [(None, None)])
    w = res.x[:4]
    total = w.sum()
    weights = {k: (float(v / total) if total > 0 else 0.25) for k, v in zip(COMPONENTS, w)}
    return WeightFit(weights, float(res.x[4]), {k: float(v) for k, v in zip(COMPONENTS, w)},
                     int(len(y)), int(y.sum()))


def calibrate_bands(scores, unacceptable, targets: dict = DEFAULT_TARGETS) -> list:
    """Greedy band limits: each band is extended as far as possible while its own unacceptable rate stays at or
    below its target. Returns a list of (upper_limit, RiskLevel) usable as `bands` in hrs.risk_level."""
    s = np.asarray(scores, float)
    u = np.asarray(unacceptable, float)
    order = np.argsort(s, kind="stable")
    s, u = s[order], u[order]
    values = np.unique(s)
    bands, lower = [], -np.inf
    for level in (RiskLevel.LOW, RiskLevel.MODERATE, RiskLevel.HIGH, RiskLevel.CRITICAL):
        best = lower
        for t in values[values > lower]:
            m = (s > lower) & (s <= t)
            if u[m].mean() <= targets[level]:
                best = t
        upper = float(best) if np.isfinite(best) else -1e-9       # empty band if nothing qualifies
        bands.append((upper, level))
        lower = max(lower, best)
    bands.append((100.0, RiskLevel.UNACCEPTABLE))
    return bands


def band_report(scores, unacceptable, bands) -> list[dict]:
    s = np.asarray(scores, float)
    u = np.asarray(unacceptable, float)
    out, lower = [], -np.inf
    for upper, level in bands:
        m = (s > lower) & (s <= upper)
        out.append({"band": level.value, "upper": upper, "n": int(m.sum()),
                    "unacceptable_rate": float(u[m].mean()) if m.any() else None})
        lower = max(lower, upper)
    return out
