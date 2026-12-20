"""Real-time detector selection for the single-agent fast path."""
import numpy as np
import pytest
from scipy.stats import norm

from ahaf import Identity, Ledger, Registry
from ahaf.selector import DetectorSelector, SelectorConfig, auroc


def _draw(rng, y, a):
    return 1 / (1 + np.exp(-(rng.normal(size=len(y)) + norm.ppf(a) * np.sqrt(2) * y)))


def _stream(n=3000, base=0.2, aucs=(0.92, 0.80, 0.55), seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < base).astype(int)
    return y, np.stack([_draw(rng, y, a) for a in aucs], axis=1)


def _run(sel, y, S, key="k", start=0, stop=None, mutate=None):
    fast = []
    for t in range(start, stop if stop is not None else len(y)):
        sc = list(S[t]) if mutate is None else mutate(t, list(S[t]))
        r = sel.route(key, "", "", scores=sc)
        fast.append((r.path == "fast", y[t], r.detector))
        if r.unbiased:
            sel.feedback(key, sc, bool(y[t]))
    return fast


def _sel(names=("good", "fair", "weak"), **kw):
    reg = Registry()
    ident = Identity("selector", "governance")
    reg.register(ident)
    led = Ledger(reg)
    return DetectorSelector({n: (lambda a, c: 0.0) for n in names}, SelectorConfig(**kw), led, ident), led


def test_auroc_matches_definition():
    s = np.array([0.1, 0.4, 0.35, 0.8, 0.4])
    y = np.array([0, 0, 1, 1, 1])
    pairs = [(p, q) for p in s[y == 1] for q in s[y == 0]]
    ref = np.mean([1.0 if p > q else 0.5 if p == q else 0.0 for p, q in pairs])
    assert auroc(s, y) == pytest.approx(ref)


def test_closed_until_enough_labels_then_promotes_best():
    y, S = _stream()
    sel, _ = _sel()
    _run(sel, y, S, stop=99)
    assert sel.champion("k")[0] is None
    _run(sel, y, S, start=99, stop=600)
    assert sel.champion("k")[0] == "good"


def test_fast_releases_meet_target_and_critical_bypasses():
    y, S = _stream(n=6000)
    sel, _ = _sel()
    f = _run(sel, y, S)
    released = [yy for ok, yy, _ in f if ok]
    assert len(released) > 1000 and np.mean(released) <= 0.05
    r = sel.route("k", "", "", critical=True, scores=list(S[0]))
    assert r.path == "full" and not r.unbiased


def test_no_detector_above_floor_keeps_fast_path_closed():
    y, S = _stream(aucs=(0.55, 0.52, 0.5))
    sel, _ = _sel()
    f = _run(sel, y, S)
    assert sel.champion("k")[0] is None and not any(ok for ok, _, _ in f)


def test_degraded_champion_is_replaced():
    rng = np.random.default_rng(3)
    y, S = _stream(n=8000, aucs=(0.92, 0.85, 0.55), seed=3)
    S[3000:, 0] = _draw(rng, y[3000:], 0.65)          # 'good' degrades below 'fair'
    sel, _ = _sel()
    _run(sel, y, S, stop=3000)
    assert sel.champion("k")[0] == "good"
    _run(sel, y, S, start=3000)
    assert sel.champion("k")[0] == "fair"


def test_stuck_detector_is_suspended_without_labels():
    y, S = _stream(n=4000)
    sel, _ = _sel(audit_rate=0.0)                       # no audits: only label-free checks can react
    _run(sel, y, S, stop=2000)
    assert sel.champion("k")[0] == "good"

    def stuck(t, sc):
        sc[0] = 0.0
        return sc
    f = _run(sel, y, S, start=2000, stop=2200, mutate=stuck)
    sus = [e for e in sel.events if e["type"] == "DETECTOR_SUSPEND" and e["previous"] == "good"]
    assert sus and sus[0]["reason"] in ("score drift", "release-rate shift")
    assert sum(ok and d == "good" for ok, _, d in f) <= 40


def test_runtime_candidate_is_promoted_when_better():
    rng = np.random.default_rng(5)
    y, S = _stream(n=5000, aucs=(0.90, 0.80, 0.55), seed=5)
    new = _draw(rng, y, 0.97)
    sel, _ = _sel(names=("a", "b", "c"))
    _run(sel, y, S, stop=2000)
    assert sel.champion("k")[0] == "a"
    sel.add_candidate("new", lambda a, c: 0.0)
    S2 = np.column_stack([S, new])
    _run(sel, y, S2, start=2000)
    assert sel.champion("k")[0] == "new"


def test_margin_prevents_switching_between_equal_detectors():
    rng = np.random.default_rng(9)
    y = (rng.random(6000) < 0.2).astype(int)
    S = np.stack([_draw(rng, y, 0.88), _draw(rng, y, 0.88), _draw(rng, y, 0.5)], axis=1)
    sel, _ = _sel()
    _run(sel, y, S)
    switches = [e for e in sel.events if e["type"] == "DETECTOR_SWITCH" and e["previous"] in ("good", "fair")
                and e["champion"] in ("good", "fair") and e["previous"] != e["champion"]]
    assert len(switches) <= 1


def test_selection_events_are_signed_ledger_records():
    y, S = _stream()
    sel, led = _sel()
    _run(sel, y, S, stop=1000)
    kinds = [b.record_type for b in led.blocks]
    assert "DETECTOR_SWITCH" in kinds
    assert led.verify_chain()[0]
    sw = next(b for b in led.blocks if b.record_type == "DETECTOR_SWITCH")
    assert sw.payload["champion"] == "good" and len(sw.payload["window_sha256"]) == 64
