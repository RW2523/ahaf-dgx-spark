"""Kaggle RAG dataset without the template parser: the generic sentence claims and model-free text evaluators
(ahaf.text_eval) score each answer against the raw Provided_Context. Shows how much the earlier F1 of 0.993
depended on the dataset-specific parser.

    python experiments/kaggle_rag/run_template_free.py --csv RAG_Context_Adherence_And_Hallucination_Benchmark.csv
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ahaf import Document, Identity, Response, Verdict  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402
from ahaf.text_eval import TextEvaluator, claims_from_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "template_free.json"))
a = ap.parse_args()
df = pd.read_csv(a.csv)
fams = ["number", "entity", "overlap"]
evs = [TextEvaluator(Identity(f"t-{f}", "evaluator"), family=f) for f in fams]
scores = {f: [] for f in fams + ["ensemble"]}
preds = {f: [] for f in fams + ["ensemble"]}
for r in df.itertuples():
    ctx = GroundedContext(r.Interaction_ID, "medium", [Document("C", "ctx", True, (), r.Provided_Context)])
    resp = Response(r.LLM_Model_Name, r.LLM_Generated_Response, claims_from_text(r.LLM_Generated_Response, "C"))
    res = [e.evaluate(resp, ctx) for e in evs]
    for f, e in zip(fams, res):
        scores[f].append(e.hrs)
        preds[f].append(int(not e.verdicts or any(v is not Verdict.SUPPORT for v in e.verdicts)))
    scores["ensemble"].append(statistics.median(e.hrs for e in res))
    k = len(resp.claims)
    cons = [Counter(e.verdicts[i] for e in res).most_common(1)[0][0] for i in range(k)]
    preds["ensemble"].append(int(not cons or any(v is not Verdict.SUPPORT for v in cons)))
y = df.Is_Hallucination.values
out = {f: {"accuracy": accuracy_score(y, preds[f]), "precision": precision_score(y, preds[f]),
           "recall": recall_score(y, preds[f]), "f1": f1_score(y, preds[f]), "auroc": roc_auc_score(y, scores[f])}
       for f in scores}
df["pred"] = preds["ensemble"]
out["ensemble_detected_by_type"] = df.groupby(df.Hallucination_Type.fillna("Faithful")).pred.mean().round(4).to_dict()
Path(a.out).write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
