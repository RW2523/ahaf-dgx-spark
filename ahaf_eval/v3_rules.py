"""Refusal rule x release limit, source-out, equal-weight fusion (and with the refusal share as a feature)."""
import v3_eval as V
from ahaf import fit_fusion
from ahaf.fusion import REFUSED
from collections import Counter
rel = V.reliability(V.DEV)
def fitq(R, grp):
    n = Counter(V.SOURCE[r["set"]] for r in R)
    return fit_fusion({f: [r[f] for r in R] for f in V.FAMILIES}, {REFUSED: [r["refused_share"] for r in R]} if grp else {}, [r["y"] for r in R], l2=1e-4, sample_weight=[1 / n[V.SOURCE[r["set"]]] for r in R], equal_detectors=True)
N = {s: len(V.fe.QSet(s).items) for s in V.DEV}
for grp in (0, 1):
    P = {s: [V.prob(fitq(V.others(s), grp), r) for r in V.get(s)] for s in V.DEV}
    print("=== refusal share in the score:", bool(grp))
    for k in (1, 2, 3, 4):
        for t in (5, 10, 15, 20, 30, 40, 50):
            tot = bad = 0; h, c = [], []
            for s in V.DEV:
                ch = [r for r in V.choose(V.get(s), P[s], t, rel).values() if r and r["refused_share"] * 4 < k]
                b = sum(r["y"] for r in ch); tot += len(ch); bad += b; h.append(round(100 * b / N[s], 1)); c.append(round(100 * (len(ch) - b) / (N[s] / 2), 1))
            print(f"refuse at {k}, limit {t:3d}: halluc/100 {h}  correct/100 {c}  share {bad}/{tot} = {bad/tot:.3f} ucb {V.ucb(bad, tot):.3f}")
