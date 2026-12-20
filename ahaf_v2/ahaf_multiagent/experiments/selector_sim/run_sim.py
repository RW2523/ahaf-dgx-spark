"""Controlled stream for the real-time detector selector: detectors of known quality, a degradation, a new detector.

One operating context, 20,000 non-critical requests, 20% hallucinated. Detector scores are sigmoid(z) with
z ~ N(mu * y, 1), so a detector's AUROC is Phi(mu / sqrt 2):

  A 0.92, B 0.85, C 0.75, D 0.60 (below the 0.65 floor) from the start;
  at request 8,000, A degrades to 0.70 (for example after an update of its model);
  at request 14,000, a new detector E with AUROC 0.95 is registered (for example a new leaderboard leader).

Policies: static (first qualified detector and threshold, frozen, no drift check), adaptive (DetectorSelector),
and oracle (the truly best detector in each phase with its true threshold for the target, from 200,000 draws).
Full review is an oracle reviewer. Target: at most 5% hallucinated among fast-path releases.

    python experiments/selector_sim/run_sim.py [--seeds 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/ragtruth"))

from ahaf import Identity, Ledger, Registry  # noqa: E402
from ahaf.selector import DetectorSelector, SelectorConfig  # noqa: E402
from replay_selector import StaticSelector  # noqa: E402

T, BASE, TARGET = 20_000, 0.20, 0.05
T_DEGRADE, T_NEW = 8_000, 14_000
AUC = {"A": 0.92, "B": 0.85, "C": 0.75, "D": 0.60}
A_AFTER, E_AUC = 0.70, 0.95
PHASES = [(0, T_DEGRADE), (T_DEGRADE, T_NEW), (T_NEW, T)]


def mu(a):
    return norm.ppf(a) * np.sqrt(2)


def draw(rng, y, auc):
    return 1 / (1 + np.exp(-(rng.normal(size=len(y)) + mu(auc) * y)))


def stream(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(T) < BASE).astype(int)
    S = {k: draw(rng, y, a) for k, a in AUC.items()}
    S["A"][T_DEGRADE:] = draw(rng, y[T_DEGRADE:], A_AFTER)
    S["E"] = draw(rng, y, E_AUC)
    return y, S


def oracle_share(auc, n=200_000, seed=99):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < BASE).astype(int)
    sc = draw(rng, y, auc)
    o = np.argsort(sc)
    c = np.cumsum(y[o]) / np.arange(1, n + 1)
    ok = np.where(c <= TARGET)[0]
    return (ok.max() + 1) / n if len(ok) else 0.0


def run(policy, seed, y, S, trace=False):
    cfg = SelectorConfig(target_rate=TARGET, seed=seed)
    reg = Registry()
    ident = Identity("detector-selector", "governance")
    reg.register(ident)
    led = Ledger(reg)
    names = ["A", "B", "C", "D"]
    cls = StaticSelector if policy == "static" else DetectorSelector
    sel = cls({n: (lambda a, c: 0.0) for n in names}, cfg, led, ident)
    fast = np.zeros(T, bool)
    champ = []
    events = []
    for t in range(T):
        if t == T_NEW:
            sel.add_candidate("E", lambda a, c: 0.0)
            names = names + ["E"]
        sc = [float(S[n][t]) for n in names]
        before = sel.champion("k")[0]
        r = sel.route("k", "", "", scores=sc)
        fast[t] = r.path == "fast"
        if r.unbiased:
            sel.feedback("k", sc, bool(y[t]))
        after = sel.champion("k")[0]
        if after != before:
            events.append((t, before, after))
        champ.append(after)
    res = {"phases": []}
    for a, b in PHASES:
        f = fast[a:b]
        res["phases"].append({"fast_share": float(f.mean()),
                              "residual": float(y[a:b][f].mean()) if f.any() else None,
                              "champion_at_end": champ[b - 1]})
    res["overall"] = {"fast_share": float(fast.mean()), "residual": float(y[fast].mean()) if fast.any() else None}
    res["events"] = events
    res["ledger_records"] = len(led.blocks)
    res["ledger_valid"] = led.verify_chain()[0]
    if trace:
        res["fast"] = fast
        res["champ"] = champ
    return res


def delay(events, t0, want):
    for t, _, new in events:
        if t >= t0 and new == want:
            return t - t0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/selector_sim/results.json")
    a = ap.parse_args()
    oracle = [oracle_share(0.92), oracle_share(0.85), oracle_share(0.95)]
    out = {"oracle_fast_share_by_phase": oracle, "runs": {"static": [], "adaptive": []}}
    for seed in range(a.seeds):
        y, S = stream(seed)
        for pol in ("static", "adaptive"):
            r = run(pol, seed, y, S, trace=(seed == 0))
            if seed == 0:
                np.savez_compressed(a.out.parent / f"trace_{pol}.npz", fast=r.pop("fast"), y=y,
                                    champ=np.array([str(c) for c in r.pop("champ")]))
            r["delay_to_B_after_degradation"] = delay(r["events"], T_DEGRADE, "B")
            r["delay_A_removed"] = next((t - T_DEGRADE for t, old, new in r["events"]
                                         if t >= T_DEGRADE and old == "A"), None)
            r["delay_to_E"] = delay(r["events"], T_NEW, "E")
            out["runs"][pol].append(r)
            print(seed, pol, r["overall"], [p["champion_at_end"] for p in r["phases"]],
                  r["delay_A_removed"], r["delay_to_E"], flush=True)

    def agg(pol, f):
        v = [f(r) for r in out["runs"][pol]]
        v = [x for x in v if x is not None]
        return {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)} if v else None
    summ = {}
    for pol in ("static", "adaptive"):
        s = {}
        for i in range(3):
            s[f"phase{i + 1}_fast"] = agg(pol, lambda r, i=i: r["phases"][i]["fast_share"])
            s[f"phase{i + 1}_resid"] = agg(pol, lambda r, i=i: r["phases"][i]["residual"])
            s[f"phase{i + 1}_champions"] = [r["phases"][i]["champion_at_end"] for r in out["runs"][pol]]
        s["overall_fast"] = agg(pol, lambda r: r["overall"]["fast_share"])
        s["overall_resid"] = agg(pol, lambda r: r["overall"]["residual"])
        s["delay_A_removed"] = agg(pol, lambda r: r["delay_A_removed"])
        s["delay_to_E"] = agg(pol, lambda r: r["delay_to_E"])
        s["ledger_valid_all"] = all(r["ledger_valid"] for r in out["runs"][pol])
        summ[pol] = s
    out["summary"] = summ
    a.out.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"oracle": oracle, "summary": summ}, indent=1, default=str))


if __name__ == "__main__":
    main()
