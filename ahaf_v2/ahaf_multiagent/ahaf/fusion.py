"""Stage 5 fusion: one fitted probability from several different detectors, instead of the median of their scores.

The median of n HRS values assumes the evaluators use one scale and are equally good. Detectors of different families
do neither, so a strong detector is outvoted by weak ones. A `FusionModel` is a logistic regression over

  * one risk in [0, 1] per evaluator family (its logit, so that a confident detector can dominate), and
  * group features no evaluator of a single answer can see: the share of generators that refused, and the share of
    the other answers that disagree with this one in meaning.

Every detector weight is constrained to be non-negative: a detector may be ignored, never used against its own
direction. The output is the estimated probability that the answer is unacceptable. 100 x that probability is the
aggregated score of the answer, so the whole 0-100 range is reachable and the bands of Table VI read as rates.

A model is fitted on labelled requests with `fit_fusion`, and its release limit is set with `release_limit`, which
bounds the hallucinated share among released answers with a one-sided Clopper-Pearson bound.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Optional

REFUSED = "refused_share"
DISAGREE = "disagree_share"
GROUP_FEATURES = (REFUSED, DISAGREE)
_EPS = 1e-4


def logit(p: float) -> float:
    p = min(1 - _EPS, max(_EPS, float(p)))
    return math.log(p / (1 - p))


@dataclass(frozen=True)
class FusionModel:
    """`weights` maps a family (or group feature) to its coefficient; `limits` maps a stage 2 risk class to the
    largest aggregated score (0-100) that may be released, with a required "default" entry."""
    weights: dict
    intercept: float
    limits: dict = field(default_factory=lambda: {"default": 50.0})
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if "default" not in self.limits:
            raise ValueError('fusion limits need a "default" entry')
        if any(not 0.0 <= v <= 100.0 for v in self.limits.values()):
            raise ValueError("fusion limits must lie in [0, 100]")

    @property
    def families(self) -> list[str]:
        return [k for k in self.weights if k not in GROUP_FEATURES]

    def limit(self, risk_class: Optional[str] = None) -> float:
        return self.limits.get(risk_class, self.limits["default"])

    def probability(self, risks: dict, group: Optional[dict] = None) -> float:
        """`risks`: family -> risk in [0, 1]. A missing family raises: a silent default would hide a dead detector."""
        group = group or {}
        z = self.intercept
        for name, w in self.weights.items():
            if name in GROUP_FEATURES:
                z += w * float(group.get(name, 0.0))
            else:
                if name not in risks:
                    raise ValueError(f"fusion model needs a score from evaluator family {name!r}")
                z += w * logit(risks[name])
        return 1 / (1 + math.exp(-max(-700.0, min(700.0, z))))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "FusionModel":
        return cls(**json.loads(text))


def fit_fusion(risks: dict, group: dict, y, l2: float = 1e-2, limits: Optional[dict] = None,
               meta: Optional[dict] = None, sample_weight=None, equal_detectors: bool = False) -> FusionModel:
    """`risks`: family -> array of risks; `group`: group feature -> array; `y`: 1 = unacceptable answer.
    `sample_weight` balances labelled sets of different size, so that one source does not set the weights alone.
    `equal_detectors` gives every detector family the same coefficient, so that the fit only calibrates the average of
    their logits. With few labelled sources this transfers better to a new one than separate weights do."""
    import numpy as np
    from scipy.optimize import minimize
    names = [*risks, *group]
    y = np.asarray(y, float)
    if y.min() == y.max():
        raise ValueError("fitting needs both acceptable and unacceptable answers")
    det = [np.array([logit(v) for v in risks[k]]) for k in risks]
    if equal_detectors:
        det = [sum(det) / len(det)]
    X = np.column_stack(det + [np.asarray(group[k], float) for k in group])
    if len(X) != len(y):
        raise ValueError("features and labels differ in length")
    sd = np.where(X.std(0) > 0, X.std(0), 1.0)         # the penalty acts on standardised columns
    Z = X / sd
    v = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    v = v / v.sum()

    def loss(p):
        z = Z @ p[:-1] + p[-1]
        r = v * (1 / (1 + np.exp(-z)) - y)
        return (np.sum(v * (np.logaddexp(0, z) - y * z)) + l2 * np.sum(p[:-1] ** 2),
                np.append(Z.T @ r + 2 * l2 * p[:-1], r.sum()))
    res = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * X.shape[1] + [(None, None)])
    w = res.x[:-1] / sd
    if equal_detectors:
        w = np.r_[np.full(len(risks), w[0] / len(risks)), w[1:]]
    return FusionModel({k: float(v) for k, v in zip(names, w)}, float(res.x[-1]),
                       limits or {"default": 50.0}, {"n": int(len(y)), "positives": int(y.sum()), **(meta or {})})


def release_limit(scores, unacceptable, target: float, confidence: float = 0.95, min_support: int = 30, grid=None):
    """Largest limit t such that, among answers with score <= t, the one-sided Clopper-Pearson upper bound of the
    unacceptable share is at most `target`. None when no limit qualifies. `scores` are 0-100.

    Looking at many limits and keeping the best one weakens the stated confidence. With a `grid` fixed before the
    labels are seen, each limit is tested at 1 - (1 - confidence) / len(grid), so the bound holds for the limit that
    is returned (Bonferroni), for requests drawn like the calibration requests. Without a grid every observed score
    is tried at the nominal confidence, as in ahaf.selector, and the bound is a guide."""
    import numpy as np
    from scipy.stats import beta
    s, u = np.asarray(scores, float), np.asarray(unacceptable, float)
    level = confidence if grid is None else 1 - (1 - confidence) / len(grid)
    best = None
    for t in sorted(set(s.tolist()) if grid is None else grid):
        m = s <= t
        n, k = int(m.sum()), int(u[m].sum())
        if n < min_support:
            continue
        ucb = 1.0 if k == n else float(beta.ppf(level, k + 1, n - k))
        if ucb <= target:
            best = float(t)
    return best
