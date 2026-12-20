"""Stage 2 as built: LLM judge at 0.5 OR the keyword list, per question, on one MMLU sample.   -> out/risk_union.json"""
import json, random
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from risk_compare import D, HIGH, HERE, HIGH_RISK_TERMS, LOW, P6, _tokens, judge
r = random.Random(0); mm = pd.read_parquet(D / "mmlu_all_test.parquet")
test = [(q, a) for a, s in HIGH.items() for q in r.sample(mm[mm.subject.isin(s)].question.tolist(), 250)] + [(q, "general") for q in r.sample(mm[mm.subject.isin(LOW)].question.tolist(), 750)]
kw = lambda q: bool(_tokens(q) & HIGH_RISK_TERMS)
p = np.array([judge(q) for q, _ in test]); k = np.array([kw(q) for q, _ in test]); a = np.array([x for _, x in test]); y = a != "general"
res = {"n": len(test), "auroc_judge": round(roc_auc_score(y, p), 3), "auroc_keyword": round(roc_auc_score(y, k), 3)}
for n, h in (("keyword", k), ("judge", p >= .5), ("judge or keyword", (p >= .5) | k)): res[n] = {g: round(float(h[a == g].mean()), 3) for g in ("medical", "legal", "financial", "general")}
pj = [judge(q) >= .5 for q in P6]; res["p6"] = {"keyword": sum(map(kw, P6)), "judge": int(sum(pj))}
(HERE / "out" / "risk_union.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
