"""Which aggregation transfers across sources? Source-out AUROC, log loss, and the released / hallucinated trade-off."""
import numpy as np, json
from sklearn.metrics import roc_auc_score, log_loss
import v3_eval as V
from ahaf.fusion import logit
rel = V.reliability(V.DEV); N = {s: len(V.fe.QSet(s).items) for s in V.DEV}
def mean_logit(R): return np.array([np.mean([logit(r[f]) for f in V.FAMILIES]) for r in R])
def evalp(name, f):
    """f(train_rows, test_rows) -> scores 0-100"""
    P = {s: np.array(f(V.others(s), V.get(s))) for s in V.DEV}
    au = [roc_auc_score([r["y"] for r in V.get(s)], P[s]) for s in V.DEV]
    ll = [log_loss([r["y"] for r in V.get(s)], np.clip(P[s] / 100, 1e-3, 1 - 1e-3)) for s in V.DEV]
    # hallucinated per 100 at the limit that keeps 90 correct per 100 answerable, per set (threshold-free comparison)
    h = []
    for s in V.DEV:
        best = None
        for t in np.unique(np.round(P[s], 1)):
            c = [x for x in V.choose(V.get(s), P[s], t, rel).values() if x]
            if sum(1 - x["y"] for x in c) / (N[s] / 2) >= .88: best = 100 * sum(x["y"] for x in c) / N[s]; break
        h.append(None if best is None else round(best, 1))
    print(f"{name:44s} AUROC {np.round(au,3)} mean {np.mean(au):.3f} | logloss {np.round(ll,3)} mean {np.mean(ll):.3f} | halluc/100 at 88% correct {h}")
for l2 in (0.001, 0.01, 0.03, 0.1, 0.3):
    for g in ((), (V.REFUSED,), (V.REFUSED, V.DISAGREE)):
        evalp(f"fusion l2={l2} group={len(g)}", lambda tr, te: [V.prob(V.fit(tr, group=g, l2=l2), r) for r in te])
def platt(tr, te, refusal=False):
    from sklearn.linear_model import LogisticRegression
    F = lambda R: np.column_stack([mean_logit(R)] + ([[r["refused_share"] for r in R]] if refusal else []))
    m = LogisticRegression(C=100).fit(F(tr), [r["y"] for r in tr]); return 100 * m.predict_proba(F(te))[:, 1]
evalp("equal-weight mean logit + Platt", platt); evalp("equal-weight mean logit + refusals + Platt", lambda a, b: platt(a, b, True))
evalp("median of risks", lambda tr, te: [100 * float(np.median([r[f] for f in V.FAMILIES])) for r in te])
evalp("MiniCheck question-aware", lambda tr, te: [100 * r["minicheck-qa"] for r in te])
