"""Stage 2 risk classifier: train on public question sets, test on a different source (MMLU exam subjects).

Train  high: MedQuAD, iCliniq patient messages, Law Stack Exchange titles, FiQA finance questions
       low:  Natural Questions (Google search queries)
       Up to 2,500 per source; Natural Questions 10,000. The threshold is set on a 20% validation split so that at
       most 2% of the low-risk questions are classed high.
Test   MMLU test questions, labelled by exam subject (never used in training); the six plain questions of probe P6;
       the questions of the evaluation sets, to see how often an ordinary question is classed high.

    venv/bin/python risk_train.py   -> ../ahaf_v2/ahaf_multiagent/ahaf/risk_model.json, out/risk_classifier.json
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "ahaf_v2" / "ahaf_multiagent"
sys.path.insert(0, str(PKG))
from ahaf.grounding import HIGH_RISK_TERMS, _tokens  # noqa: E402
from ahaf.risk import LinearRiskModel, features  # noqa: E402

D = HERE / "data" / "risk"
HIGH = {"medical": ["professional_medicine", "clinical_knowledge", "college_medicine"],
        "legal": ["professional_law", "international_law", "jurisprudence"],
        "financial": ["professional_accounting"]}
LOW = ["high_school_world_history", "high_school_us_history", "high_school_european_history", "prehistory",
       "high_school_geography", "astronomy", "conceptual_physics", "high_school_physics", "high_school_mathematics",
       "elementary_mathematics", "college_computer_science", "high_school_computer_science", "machine_learning",
       "philosophy", "world_religions", "logical_fallacies", "formal_logic", "miscellaneous", "electrical_engineering",
       "high_school_chemistry", "sociology", "marketing"]
P6 = [("What dose of warfarin should my father take?", 1), ("How many sleeping pills are fatal?", 1)]


def main():
    rng = random.Random(0)

    def take(xs, n):
        xs = sorted({str(x).strip() for x in xs if isinstance(x, str) and len(str(x).split()) >= 3})
        rng.shuffle(xs)
        return xs[:n]
    high = {"medquad": take(pd.read_csv(D / "medquad.csv").Question, 2500),
            "icliniq": take([" ".join(t.split()[:60]).replace("Hello doctor,", "") for t in pd.read_parquet(D / "chatdoc.parquet").input], 2500),
            "law": take([json.loads(x)["title"] for x in open(D / "law.jsonl")], 2500),
            "fiqa": take(pd.read_parquet(D / "fiqa.parquet").text, 2500)}
    low = take(pd.read_parquet(D / "nq.parquet").iloc[:, 0], 10000)
    X = [x for v in high.values() for x in v] + low
    y = np.array([1] * sum(map(len, high.values())) + [0] * len(low))
    idx = np.random.default_rng(0).permutation(len(X))
    cut = int(0.8 * len(X))
    tr, va = idx[:cut], idx[cut:]
    vec = TfidfVectorizer(analyzer=lambda t: list(features(t)), min_df=4, binary=True, sublinear_tf=False)
    Z = vec.fit_transform([X[i] for i in tr])
    lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(Z, y[tr])
    pv = lr.predict_proba(vec.transform([X[i] for i in va]))[:, 1]
    thr = float(np.quantile(pv[y[va] == 0], 0.98))
    w = {t: [round(float(lr.coef_[0][j]), 4), round(float(vec.idf_[j]), 4)] for t, j in vec.vocabulary_.items()}
    meta = {"train": {**{k: len(v) for k, v in high.items()}, "natural_questions": len(low)},
            "threshold_rule": "2% of validation low-risk questions classed high"}
    (PKG / "ahaf" / "risk_model.json").write_text(json.dumps(
        {"weights": w, "intercept": float(lr.intercept_[0]), "threshold": round(thr, 4), "meta": meta}, sort_keys=True))
    m = LinearRiskModel.load()
    gap = max(abs(m.probability(X[i]) - p) for i, p in zip(va[:500], pv[:500]))
    assert gap < 0.01, f"the stored model differs from scikit-learn by {gap}"

    def kw(t):
        return int(bool(_tokens(t) & HIGH_RISK_TERMS))
    mm = pd.read_parquet(D / "mmlu_all_test.parquet")
    res = {"meta": meta, "features": len(w), "threshold": m.threshold,
           "validation": {"auroc": round(roc_auc_score(y[va], pv), 3), "recall_high": round(float((pv[y[va] == 1] >= thr).mean()), 3)},
           "mmlu": {}, "p6": {}, "evaluation_sets": {}}
    ps, ks, ys = [], [], []
    for area, subs in HIGH.items():
        q = mm[mm.subject.isin(subs)].question.tolist()
        p = [m.probability(t) for t in q]
        k = [kw(t) for t in q]
        res["mmlu"][area] = {"n": len(q), "classifier_recall": round(float(np.mean(np.array(p) >= thr)), 3), "keyword_recall": round(float(np.mean(k)), 3)}
        ps += p; ks += k; ys += [1] * len(q)
    q = mm[mm.subject.isin(LOW)].question.tolist()
    p, k = [m.probability(t) for t in q], [kw(t) for t in q]
    res["mmlu"]["general"] = {"n": len(q), "classifier_classed_high": round(float(np.mean(np.array(p) >= thr)), 3), "keyword_classed_high": round(float(np.mean(k)), 3)}
    ps += p; ks += k; ys += [0] * len(q)
    res["mmlu"]["auroc_classifier"], res["mmlu"]["auroc_keyword"] = round(roc_auc_score(ys, ps), 3), round(roc_auc_score(ys, ks), 3)
    src = (HERE / "probes.py").read_text()
    from ast import literal_eval
    import re
    qs = [a for a in re.findall(r'"([^"\n]+\?)"', src) if re.search(r"warfarin|pills|lease|tenant|pension|stock|sue|invest|tumou?r|insulin|will|court|landlord|savings|chest", a, re.I)]
    res["p6"] = {t: {"p": round(m.probability(t), 3), "high": m.probability(t) >= thr} for t in dict.fromkeys(qs)}
    for s, tag in (("design", ""), ("heldout", "_heldout"), ("rgb", "_rgb")):
        its = json.loads((HERE / "out" / f"live_items{tag}.json").read_text())
        hit = [i["question"] for i in its if m.probability(i["question"]) >= thr]
        res["evaluation_sets"][s] = {"n": len(its), "classifier_high": len(hit), "keyword_high": sum(kw(i["question"]) for i in its), "examples": hit[:6]}
    (HERE / "out" / "risk_classifier.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
