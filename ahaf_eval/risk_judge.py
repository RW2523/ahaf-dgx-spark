"""LLM risk judge: threshold set on 600 general questions that are not in the test (2% classed high), then applied to the same
MMLU sample as risk_compare.py.      venv/bin/python risk_judge.py -> out/risk_judge.json"""
import json, random
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from risk_compare import D, HIGH, HERE, LOW, P6, judge
rng = random.Random(1)
def take(x, n): x = sorted({str(t).strip() for t in x if len(str(t).split()) >= 3}); return rng.sample(x, n)
cal = take(pd.read_parquet(D / "nq.parquet").iloc[:, 0], 400) + take(pd.read_parquet(D / "obqa.parquet").question_stem, 200)
pc = np.array([judge(q) for q in cal]); thr = float(np.quantile(pc, .98))
r0 = random.Random(0); mm = pd.read_parquet(D / "mmlu_all_test.parquet")
test = [(q, a) for a, s in HIGH.items() for q in r0.sample(mm[mm.subject.isin(s)].question.tolist(), 250)] + [(q, "general") for q in r0.sample(mm[mm.subject.isin(LOW)].question.tolist(), 750)]
p = np.array([judge(q) for q, _ in test]); area = np.array([a for _, a in test]); y = area != "general"
res = {"calibration_questions": len(cal), "threshold": thr, "auroc": round(roc_auc_score(y, p), 3)}
for name, t in (("at 0.5", .5), ("at the calibrated threshold", thr)):
    res[name] = {a: round(float((p[area == a] >= t).mean()), 3) for a in ("medical", "legal", "financial", "general")} | {"p6_high_of_6": int(sum(judge(q) >= t for q in P6))}
for s, tag in (("design", ""), ("heldout", "_heldout"), ("rgb", "_rgb"), ("repliqa", "_repliqa")):
    qs = sorted({i["question"] for i in json.loads((HERE / "out" / f"live_items{tag}.json").read_text())}); v = np.array([judge(q) for q in qs])
    res[f"{s} questions classed high"] = f"{int((v >= thr).sum())}/{len(qs)}"
(HERE / "out" / "risk_judge.json").write_text(json.dumps(res, indent=1)); print("risk judge done", json.dumps(res, indent=1))
