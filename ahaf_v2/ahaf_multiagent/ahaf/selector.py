"""Real-time detector selection for the single-agent AHAF fast path (non-critical requests).

For each operating context (key = domain, generator model, ...), the selector keeps a sliding window of
*unbiased* labeled outcomes: requests that full review labeled either because they were drawn into a random
audit sample, or because the fast path was closed when they arrived. Every candidate detector is scored on
these requests in shadow, off the request path. After every new label the selector

  1. recomputes the AUROC of each candidate on the window;
  2. keeps, promotes, or replaces the champion (paired-bootstrap test with a margin, so it does not flap);
  3. recalibrates the champion's release threshold so that the hallucinated share among requests it would
     release stays within the target (upper confidence bound by default);
  4. writes every promotion, switch, suspension and recalibration to the ledger as a signed record.

Between labels, a label-free drift check compares the champion's recent live scores with its scores at
promotion (two-sample Kolmogorov-Smirnov test). A significant shift suspends the champion at once and closes
the fast path for that key until enough new labels re-qualify a detector.

Routing: critical requests always take the full path. A non-critical request is released on the fast path
only if the champion's risk is at or below the calibrated threshold; otherwise it takes the full path.
An audited request always takes the full path, and its would-be fast decision is recorded for monitoring.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Hashable, Optional

import numpy as np
from scipy.stats import beta as _beta
from scipy.stats import binomtest, ks_2samp, rankdata

Scorer = Callable[[str, str], float]      # (answer, context) -> risk in [0, 1]; higher = more likely hallucinated


@dataclass
class SelectorConfig:
    window: int = 300              # unbiased labeled outcomes kept per key
    min_labels: int = 100          # labels needed before any detector can be promoted
    min_positives: int = 10        # hallucinated examples needed in the window
    auroc_floor: float = 0.65      # Stage A screen: a detector below this is never used
    margin: float = 0.02           # a challenger must beat the champion's AUROC by at least this ...
    bootstrap: int = 200           # ... and the paired-bootstrap 95% lower bound of the gain must exceed 0
    target_rate: float = 0.05      # max hallucinated share among fast-path releases (non-critical tier)
    bound: str = "ucb"             # "ucb": one-sided 95% Clopper-Pearson bound must meet the target; "point"
    min_support: int = 30          # labeled would-be releases needed to set a threshold
    audit_rate: float = 0.2        # share of fast-path-eligible requests sent to full review as a random audit
    drift_window: int = 100        # most recent live champion scores compared with the reference
    drift_min: int = 20            # live scores needed before the label-free checks run ...
    drift_every: int = 5           # ... and they run every this many requests of the key
    drift_alpha: float = 1e-3      # p-value (KS or binomial) that suspends the champion
    seed: int = 0


@dataclass
class Route:
    path: str                      # "fast" (released by the single detector) or "full"
    detector: Optional[str]
    risk: Optional[float]
    threshold: Optional[float]
    audited: bool                  # random audit: full review, labels feed the window
    unbiased: bool                 # full review label of this request may enter the window
    would_release: bool            # fast decision the champion would have made (for audited requests)


@dataclass
class _KeyState:
    labels: deque
    champion: Optional[str] = None
    threshold: Optional[float] = None
    aurocs: dict = field(default_factory=dict)
    reference: Optional[np.ndarray] = None
    live: deque = field(default_factory=lambda: deque(maxlen=100))
    live_release: deque = field(default_factory=lambda: deque(maxlen=100))
    since_check: int = 0
    version: int = 0


def auroc(s: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC with ties counted as one half."""
    s, y = np.asarray(s, dtype=float), np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class DetectorSelector:
    def __init__(self, candidates: dict[str, Scorer], config: SelectorConfig | None = None,
                 ledger=None, identity=None) -> None:
        if not candidates:
            raise ValueError("at least one candidate detector is required")
        self.candidates = dict(candidates)
        self.names = list(self.candidates)
        self.cfg = config or SelectorConfig()
        self.ledger, self.identity = ledger, identity
        self.rng = random.Random(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)
        self.state: dict[Hashable, _KeyState] = {}
        self.events: list[dict] = []

    # ------------------------------------------------------------------ state and records
    def _st(self, key) -> _KeyState:
        if key not in self.state:
            self.state[key] = _KeyState(labels=deque(maxlen=self.cfg.window),
                                        live=deque(maxlen=self.cfg.drift_window),
                                        live_release=deque(maxlen=self.cfg.drift_window))
        return self.state[key]

    def champion(self, key) -> tuple[Optional[str], Optional[float]]:
        st = self._st(key)
        return st.champion, st.threshold

    def _record(self, kind: str, key, **payload) -> None:
        st = self._st(key)
        st.version += 1
        win = [[None if v != v else round(float(v), 6) for v in s] + [int(y)] for s, y in st.labels]
        payload = {"key": str(key), "version": st.version, "champion": st.champion, "threshold": st.threshold,
                   "n_labels": len(st.labels),
                   "window_sha256": hashlib.sha256(json.dumps(win).encode()).hexdigest(),
                   "aurocs": {k: (None if v != v else round(v, 4)) for k, v in st.aurocs.items()}, **payload}
        self.events.append({"type": kind, **payload})
        if self.ledger is not None and self.identity is not None:
            how = {"signer": self.identity} if self.ledger.sign_headers else {"signature": self.identity.sign(payload)}
            self.ledger.append(kind, f"selector:{key}", self.identity.agent_id, payload, **how)

    # ------------------------------------------------------------------ request path
    def score_all(self, answer: str, context: str) -> list[float]:
        return [float(self.candidates[n](answer, context)) for n in self.names]

    def route(self, key, answer: str, context: str, critical: bool = False, scores: list[float] | None = None) -> Route:
        """Decide the path of one request. `scores` may pass precomputed candidate scores (replays)."""
        st = self._st(key)
        if critical:
            return Route("full", None, None, None, False, False, False)
        if st.champion is None:
            return Route("full", None, None, None, False, True, False)
        j = self.names.index(st.champion)
        risk = float(scores[j]) if scores is not None else float(self.candidates[st.champion](answer, context))
        would = st.threshold is not None and risk <= st.threshold
        self._drift_update(key, risk, would)
        if st.champion is None:                      # suspended by the drift check on this request
            return Route("full", None, risk, None, False, True, False)
        audited = self.rng.random() < self.cfg.audit_rate
        if audited:
            return Route("full", st.champion, risk, st.threshold, True, True, would)
        return Route("fast" if would else "full", st.champion, risk, st.threshold, False, False, would)

    def _drift_update(self, key, risk: float, would: bool = False) -> None:
        """Two label-free checks on live traffic, every drift_every requests once drift_min are seen:
        (a) KS test of the champion's live scores against its scores at promotion;
        (b) one-sided binomial test of the live fast-release rate against the rate the threshold gives on the
            reference scores (catches a detector stuck at 'safe', which (a) can miss when most scores are 0)."""
        st = self._st(key)
        if st.reference is None:
            return
        st.live.append(risk)
        st.live_release.append(bool(would))
        st.since_check += 1
        if len(st.live) < self.cfg.drift_min or st.since_check < self.cfg.drift_every:
            return
        st.since_check = 0
        p_ks = ks_2samp(np.asarray(st.live), st.reference).pvalue
        p_rel = 1.0
        if st.threshold is not None:
            p0 = float(np.mean(st.reference <= st.threshold))
            if p0 < 1.0:
                k = int(sum(st.live_release))
                p_rel = binomtest(k, len(st.live_release), max(p0, 1e-6), alternative="greater").pvalue
        if min(p_ks, p_rel) < self.cfg.drift_alpha:
            old = st.champion
            st.champion, st.threshold, st.reference = None, None, None
            st.labels.clear()                        # re-qualify on fresh evidence only
            st.live.clear()
            st.live_release.clear()
            self._record("DETECTOR_SUSPEND", key, previous=old,
                         reason="score drift" if p_ks < self.cfg.drift_alpha else "release-rate shift",
                         ks_p=float(p_ks), release_p=float(p_rel))

    # ------------------------------------------------------------------ feedback path
    def feedback(self, key, scores: list[float], hallucinated: bool) -> None:
        """Add one unbiased full-review label (all candidate scores computed in shadow) and re-select."""
        st = self._st(key)
        st.labels.append((np.asarray(scores, dtype=float), int(bool(hallucinated))))
        self._reselect(key)

    def add_candidate(self, name: str, scorer: Scorer) -> None:
        """Register a new detector at run time (e.g. a new leader on a public detector leaderboard). It is scored in
        shadow on every new labeled request and can be promoted once it has min_labels labels of its own."""
        if name in self.candidates:
            raise ValueError(f"duplicate candidate {name}")
        self.candidates[name] = scorer
        self.names.append(name)
        for st in self.state.values():
            st.labels = deque(((np.append(sc, np.nan), v) for sc, v in st.labels), maxlen=self.cfg.window)
        self.events.append({"type": "CANDIDATE_ADDED", "name": name})

    def _reselect(self, key) -> None:
        st, c = self._st(key), self.cfg
        if len(st.labels) < c.min_labels:
            return
        S = np.stack([s for s, _ in st.labels])
        y = np.array([v for _, v in st.labels])
        if y.sum() < c.min_positives or y.sum() == len(y):
            return
        st.aurocs = {}
        for j, n in enumerate(self.names):
            ok = ~np.isnan(S[:, j])
            yy = y[ok]
            enough = ok.sum() >= c.min_labels and yy.sum() >= c.min_positives and yy.sum() < len(yy)
            st.aurocs[n] = auroc(S[ok, j], yy) if enough else float("nan")
        eligible = {n: a for n, a in st.aurocs.items() if a == a and a >= c.auroc_floor}
        old = st.champion
        if old is not None and old not in eligible:
            new = max(eligible, key=eligible.get) if eligible else None
            reason = "champion fell below the AUROC floor"
        elif old is None:
            new = max(eligible, key=eligible.get) if eligible else None
            reason = "promotion"
        else:
            best = max(eligible, key=eligible.get)
            new, reason = old, ""
            if best != old and eligible[best] - eligible[old] >= c.margin and self._gain_lb(S, y, best, old) > 0:
                new, reason = best, "challenger significantly better"
        thr = None
        if new is not None:
            j = self.names.index(new)
            ok = ~np.isnan(S[:, j])
            thr = self._threshold(S[ok, j], y[ok])
        if new is not None and thr is None:
            reason, new = (reason + "; " if reason else "") + "no threshold meets the target", None
        changed_det, changed_thr = new != old, thr != st.threshold
        st.champion, st.threshold = new, thr
        if changed_det:
            if new is not None:
                col = S[:, self.names.index(new)]
                st.reference = col[~np.isnan(col)].copy()
            else:
                st.reference = None
            st.live.clear()
            st.live_release.clear()
            self._record("DETECTOR_SWITCH" if new is not None else "DETECTOR_SUSPEND", key, previous=old,
                         reason=reason)
        elif changed_thr and new is not None:
            st.live.clear()
            st.live_release.clear()
            self._record("THRESHOLD_UPDATE", key, previous=old, reason="recalibration")

    def _gain_lb(self, S, y, a: str, b: str) -> float:
        ia, ib = self.names.index(a), self.names.index(b)
        ok = ~np.isnan(S[:, ia]) & ~np.isnan(S[:, ib])
        S, y = S[ok], y[ok]
        n, d = len(y), []
        for _ in range(self.cfg.bootstrap):
            idx = self.np_rng.integers(0, n, n)
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            d.append(auroc(S[idx, ia], yy) - auroc(S[idx, ib], yy))
        return float(np.percentile(d, 2.5)) if d else float("-inf")

    def _threshold(self, s: np.ndarray, y: np.ndarray) -> Optional[float]:
        """Largest score t whose would-be releases (score <= t) meet the target with enough support."""
        c = self.cfg
        order = np.argsort(s, kind="mergesort")
        s, y = s[order], y[order]
        n = np.arange(1, len(s) + 1)
        k = np.cumsum(y)
        last = np.r_[s[1:] != s[:-1], True]             # only cut between distinct scores
        if c.bound == "ucb":
            rate = np.where(k == n, 1.0, _beta.ppf(0.95, k + 1, np.maximum(n - k, 1)))
        else:
            rate = k / n
        ok = last & (n >= c.min_support) & (rate <= c.target_rate)
        return float(s[np.nonzero(ok)[0].max()]) if ok.any() else None
