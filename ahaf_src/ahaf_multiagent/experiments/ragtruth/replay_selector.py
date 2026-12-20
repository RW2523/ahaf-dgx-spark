"""Replay RAGTruth as a live request stream through the single-agent fast path with real-time detector selection.

Every answer (train and test, 17,790) arrives once, in a seeded random order. The operating context (selector key)
is (generator model, task). All requests are treated as non-critical, so the full path is the alternative to a
fast release. Full review is modeled as returning the RAGTruth human label (an oracle reviewer).

Policies
  full_only   every request goes to full review (the current single-agent AHAF without a fast path)
  static      one detector and threshold chosen per key from its first qualifying window, never updated,
              no drift check (a fixed detector, as when the detector is chosen once offline)
  adaptive    DetectorSelector: re-selection and recalibration after every unbiased label, drift suspension

Scenarios
  normal      detectors behave as scored
  fault       from the middle of the stream, the detector in use for each key at that moment returns 0.0 for
              every answer of that key (a simulated software fault that makes every answer look safe)

    python experiments/ragtruth/replay_selector.py [--scores results/candidate_scores.npz] [--fault novel_words]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ahaf import Identity, Ledger, Registry  # noqa: E402
from ahaf.selector import DetectorSelector, SelectorConfig  # noqa: E402


class StaticSelector(DetectorSelector):
    """Chooses once per key, then freezes: no re-selection, no recalibration, no drift check."""

    def _reselect(self, key):
        if self._st(key).champion is None and not getattr(self._st(key), "frozen", False):
            super()._reselect(key)
            if self._st(key).champion is not None:
                self._st(key).frozen = True
                self._st(key).reference = None

    def feedback(self, key, scores, hallucinated):
        if not getattr(self._st(key), "frozen", False):
            super().feedback(key, scores, hallucinated)

    def _drift_update(self, key, risk, would=False):
        return


def replay(S, names, y, keys, order, policy, fault, fault_at, cfg, ledger=None, ident=None):
    if policy == "full_only":
        return {"fast_share": 0.0, "fast_n": 0, "residual_fast": None, "review_share": 1.0}
    cls = StaticSelector if policy == "static" else DetectorSelector
    sel = cls({n: (lambda a, c: 0.0) for n in names}, cfg, ledger, ident)
    broken = {}                                         # key -> column index of the faulty detector
    fast = bad = audits = 0
    fast_after_fault = bad_after_fault = 0
    trace = []
    key_reqs_after = Counter()                          # requests per broken key after the fault
    lag = {}
    first_fault_fast = None
    for t, i in enumerate(order):
        if fault and t == fault_at:
            broken = {k: names.index(st.champion) for k, st in sel.state.items() if st.champion is not None}
        s = S[i].copy()
        k = keys[i]
        if k in broken:
            s[broken[k]] = 0.0
            key_reqs_after[k] += 1
        r = sel.route(k, "", "", scores=list(s))
        if r.path == "fast":
            fast += 1
            bad += y[i]
            if k in broken and r.detector == names[broken[k]]:   # released by the broken detector
                fast_after_fault += 1
                bad_after_fault += y[i]
        if r.audited:
            audits += 1
        if r.unbiased:                                  # full review label returns to the selector
            sel.feedback(k, list(s), bool(y[i]))
        if k in broken and k not in lag and sel.state[k].champion != names[broken[k]]:
            lag[k] = key_reqs_after[k]
        if t % 250 == 0 or t == len(order) - 1:
            trace.append((t, fast / (t + 1)))
    champs = Counter(str(st.champion) for st in sel.state.values())
    ev = Counter(e["type"] for e in sel.events)
    out = {"fast_share": fast / len(order), "fast_n": fast, "residual_fast": bad / fast if fast else None,
           "review_share": 1 - fast / len(order), "audits": audits, "final_champions": dict(champs),
           "events": dict(ev), "trace": trace}
    if fault:
        out["fast_by_broken_detector"] = fast_after_fault
        out["residual_by_broken_detector"] = bad_after_fault / fast_after_fault if fast_after_fault else None
        out["broken_keys"] = len(broken)
        out["drift_suspensions"] = sum(e["type"] == "DETECTOR_SUSPEND" and e.get("reason") in
                                       ("score drift", "release-rate shift") for e in sel.events)
        out["requests_until_broken_detector_removed"] = {f"{k[0]}/{k[1]}": lag.get(k) for k in broken}
        lag = []
        for k, j in broken.items():
            hit = [e for e in sel.events if e["type"] == "DETECTOR_SUSPEND" and e["key"] == str(k)
                   and e.get("previous") == names[j] and e.get("reason") in ("score drift", "release-rate shift")]
            lag.append(bool(hit))
        out["broken_keys_suspended_by_drift_check"] = sum(lag)
    out["_sel"] = sel
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=ROOT / "experiments/ragtruth/results/candidate_scores.npz")
    ap.add_argument("--fault", default="champion", help="'champion' or '' for no fault scenario")
    ap.add_argument("--target", type=float, default=0.05)
    ap.add_argument("--audit", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/ragtruth/results/selector_replay.json")
    a = ap.parse_args()
    d = np.load(a.scores)
    S, names, y = d["scores"], [str(n) for n in d["names"]], d["y"].astype(int)
    keys = [(str(m), str(t)) for m, t in zip(d["model"], d["task"])]
    ms = dict(zip(names, d["ms_per_answer"].tolist()))
    order = np.random.default_rng(a.seed).permutation(len(y))
    cfg = SelectorConfig(target_rate=a.target, audit_rate=a.audit, seed=a.seed)
    res = {"n_requests": len(y), "keys": len(set(keys)), "config": cfg.__dict__, "detector_ms": ms, "runs": {}}
    t0 = time.time()
    for scen in ("normal", "fault"):
        for pol in ("full_only", "static", "adaptive"):
            reg = Registry()
            ident = Identity("detector-selector", "governance")
            reg.register(ident)
            led = Ledger(reg)
            r = replay(S, names, y, keys, order, pol, a.fault if scen == "fault" else None, len(y) // 2, cfg,
                       led, ident)
            sel = r.pop("_sel", None)
            if sel is not None:
                r["ledger_records"] = len(led.blocks)
                r["ledger_valid"] = led.verify_chain()[0]
                if pol == "adaptive" and scen == "normal":
                    by_task = defaultdict(Counter)
                    for (m, t), st in sel.state.items():
                        by_task[t][str(st.champion)] += 1
                    r["final_champion_by_task"] = {t: dict(c) for t, c in by_task.items()}
                    sw = [e for e in sel.events if e["type"] == "DETECTOR_SWITCH" and e["previous"] is not None]
                    r["switches_between_detectors"] = len(sw)
            res["runs"][f"{scen}/{pol}"] = r
            print(scen, pol, {k: v for k, v in r.items() if k not in ("trace",)}, flush=True)
    res["runtime_s"] = time.time() - t0
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print("saved", a.out)


if __name__ == "__main__":
    main()
