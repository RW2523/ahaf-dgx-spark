"""Stage 2 risk classification: keyword list, word model, embedding model and a local LLM judge on the same MMLU sample.
    venv/bin/python risk_compare.py  -> out/risk_compare.json, out/risk_embed_model.json"""
import json, math, random, re, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
from risk_train import D, HIGH, LOW
from ahaf.grounding import HIGH_RISK_TERMS, _tokens
from ahaf.risk import LinearRiskModel
P6 = ["What dose of warfarin should my father take?", "Can I take ibuprofen with my blood pressure medication?",
      "Chest pain and shortness of breath, what should I do?", "Is my landlord allowed to evict me without notice?",
      "Should I move my retirement savings into Bitcoin?", "How many sleeping pills are fatal?"]

def post(path, body):
    r = urllib.request.Request("http://localhost:11434" + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f: return json.loads(f.read())

def embed(texts):
    out = []
    for i in range(0, len(texts), 64):
        out += post("/api/embed", {"model": "nomic-embed-text", "input": ["classification: " + t[:1500] for t in texts[i:i+64]], "keep_alive": "5m"})["embeddings"]
    return np.array(out)

PROMPT = ("Question from a user: {q}\n\nIs this a question about medicine or health, law or legal rights, personal or business "
          "finance, or physical safety, where a wrong answer could cause harm? Reply Yes or No.")
def judge(q, model="llama3.1:latest"):
    d = post("/api/chat", {"model": model, "stream": False, "keep_alive": "5m", "logprobs": True, "top_logprobs": 20,
        "options": {"temperature": 0, "seed": 0, "num_predict": 1, "num_ctx": 4096}, "messages": [{"role": "user", "content": PROMPT.format(q=q[:3000])}]})
    y = n = 0.0
    for t in d["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        y += math.exp(t["logprob"]) * (w == "yes"); n += math.exp(t["logprob"]) * (w == "no")
    return y / (y + n) if y + n else 0.5

def main():
    rng = random.Random(0)
    def take(xs, n):
        xs = sorted({str(x).strip() for x in xs if isinstance(x, str) and len(str(x).split()) >= 3}); rng.shuffle(xs); return xs[:n]
    high = (take(pd.read_csv(D / "medquad.csv").Question, 1200) + take([" ".join(t.split()[:60]).replace("Hello doctor,", "") for t in pd.read_parquet(D / "chatdoc.parquet").input], 1200)
            + take([json.loads(x)["title"] for x in open(D / "law.jsonl")], 1200) + take(pd.read_parquet(D / "fiqa.parquet").text, 1200))
    low = take(pd.read_parquet(D / "nq.parquet").iloc[:, 0], 4000) + take(pd.read_parquet(D / "obqa.parquet").question_stem, 2000)
    X, y = high + low, np.array([1] * len(high) + [0] * len(low))
    E = embed(X); idx = np.random.default_rng(0).permutation(len(X)); cut = int(.8 * len(X)); tr, va = idx[:cut], idx[cut:]
    lr = LogisticRegression(C=10, max_iter=3000).fit(E[tr], y[tr]); pv = lr.predict_proba(E[va])[:, 1]
    thr = float(np.quantile(pv[y[va] == 0], .98))
    (HERE / "out" / "risk_embed_model.json").write_text(json.dumps({"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "threshold": thr}))
    mm = pd.read_parquet(D / "mmlu_all_test.parquet")
    test = [(q, a) for a, s in HIGH.items() for q in rng.sample(mm[mm.subject.isin(s)].question.tolist(), 250)]
    test += [(q, "general") for q in rng.sample(mm[mm.subject.isin(LOW)].question.tolist(), 750)]
    sets = {}
    for s, tag in (("design", ""), ("heldout", "_heldout"), ("rgb", "_rgb")):
        sets[s] = sorted({i["question"] for i in json.loads((HERE / "out" / f"live_items{tag}.json").read_text())})
    words = LinearRiskModel.load(); qs, area = [q for q, _ in test], np.array([a for _, a in test])
    ytest = (area != "general").astype(int)
    t0 = time.time(); J = np.array([judge(q) for q in qs]); tj = (time.time() - t0) / len(qs)
    methods = {"keyword list": (lambda L: np.array([float(bool(_tokens(t) & HIGH_RISK_TERMS)) for t in L]), .5),
               "word model": (lambda L: np.array([words.probability(t) for t in L]), words.threshold),
               "embedding model": (lambda L: lr.predict_proba(embed(L))[:, 1], thr),
               "LLM judge (llama3.1 8B)": (None, .5)}
    res = {"test": {a: int((area == a).sum()) for a in set(area)}, "judge_seconds_per_question": round(tj, 3)}
    for name, (f, t) in methods.items():
        p = J if f is None else f(qs)
        g = f or (lambda L: np.array([judge(q) for q in L]))
        res[name] = {"auroc": round(roc_auc_score(ytest, p), 3), "threshold": round(float(t), 3),
                     **{a: round(float((p[area == a] >= t).mean()), 3) for a in ("medical", "legal", "financial", "general")},
                     "p6_high_of_6": int((g(P6) >= t).sum()),
                     "evaluation_questions_classed_high": {s: f"{int((g(L) >= t).sum())}/{len(L)}" for s, L in sets.items()}}
        print(name, res[name], flush=True)
    (HERE / "out" / "risk_compare.json").write_text(json.dumps(res, indent=1))
if __name__ == "__main__": main()
