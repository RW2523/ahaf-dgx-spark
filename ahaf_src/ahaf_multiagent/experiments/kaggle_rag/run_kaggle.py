"""Run the AHAF code on the Kaggle 'LLM RAG Hallucination Dataset' (30,000 rows, CC0).

Dataset: https://www.kaggle.com/datasets/datascikhan/llm-rag-hallucination-and-faithfulness-benchmark
File:    RAG_Context_Adherence_And_Hallucination_Benchmark.csv

Three experiments
  A  Detection: stage-5 evaluators (exact, normalized, token families) score every response against its
     Provided_Context; median HRS (Eq. 8) and consensus claim verdicts predict Is_Hallucination.
  B  Single-agent gate (Fig. 5, n = 1): every row through the full pipeline (approvers, verifiers, ledger);
     measures how many answers are released and how many released answers are hallucinated.
  C  Multi-agent gate (Fig. 6): rows that answer the same prompt over the same context with different models
     form one request with n = 2-4 candidate models; compared with running each candidate alone.

    python experiments/kaggle_rag/run_kaggle.py --csv path/to/RAG_Context_Adherence_And_Hallucination_Benchmark.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ahaf import (CallableGenerator, Identity, Ledger, Registry, Request, Response, Status, Verdict,  # noqa: E402
                  AHAFPipeline)
from ahaf.agents import Evaluator, PolicyApprover, Verifier  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402

from experiments.kaggle_rag.parsing import extract_claims, parse_context  # noqa: E402

FAMILIES = ["exact", "normalized", "token"]


class DatasetGrounding:
    """Stages 2-3 for a RAG dataset: the retrieved passage is given, so grounding returns that passage."""
    agent_id = "dataset-grounding"

    def __init__(self, docs: dict[str, object]):
        self.docs = docs

    def ground(self, req: Request) -> GroundedContext:
        return GroundedContext(req.request_id, "medium", [self.docs[req.request_id]])


def load(csv: str) -> pd.DataFrame:
    df = pd.read_csv(csv)
    orgs, docs, claims = [], [], []
    for r in df.itertuples():
        doc_id = "CTX-" + hashlib.sha1(r.Provided_Context.encode()).hexdigest()[:10]
        o, d = parse_context(r.Provided_Context, doc_id)
        orgs.append(o)
        docs.append(d)
        claims.append(extract_claims(r.LLM_Generated_Response, o, doc_id))
    df["doc"], df["claims"], df["n_claims"] = docs, claims, [len(c) for c in claims]
    df["type"] = df.Hallucination_Type.fillna("Faithful")
    return df


def metrics(y, pred, score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "auroc": roc_auc_score(y, score),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


# --------------------------------------------------------------------------- A: detection
def experiment_a(df: pd.DataFrame) -> dict:
    evs = [Evaluator(Identity(f"evaluator-{f}", "evaluator"), family=f) for f in FAMILIES]
    med, pred, verdict_of = [], [], []
    for r in df.itertuples():
        ctx = GroundedContext(r.Interaction_ID, "medium", [r.doc])
        resp = Response(r.LLM_Model_Name, r.LLM_Generated_Response, r.claims)
        results = [e.evaluate(resp, ctx) for e in evs]
        med.append(statistics.median(x.hrs for x in results))
        consensus = []
        for i in range(len(r.claims)):
            votes = Counter(x.verdicts[i] for x in results)
            consensus.append(votes.most_common(1)[0][0])
        verdict_of.append("+".join(sorted({v.value for v in consensus})) or "NO_CLAIMS")
        pred.append(int(not consensus or any(v is not Verdict.SUPPORT for v in consensus)))
    df["hrs"], df["pred"], df["verdicts"] = med, pred, verdict_of
    y = df.Is_Hallucination.values
    out = {"overall": metrics(y, df.pred.values, df.hrs.values)}
    out["by_type_detected"] = df.groupby("type").pred.mean().round(4).to_dict()
    out["by_model"] = {m: metrics(g.Is_Hallucination.values, g.pred.values, g.hrs.values)
                       for m, g in df.groupby("LLM_Model_Name")}
    out["verdicts_by_type"] = pd.crosstab(df.type, df.verdicts).to_dict(orient="index")
    # rows where the evidence check and the dataset label disagree
    dis = df[df.pred != df.Is_Hallucination]
    out["disagreements"] = int(len(dis))
    out["disagreement_examples"] = [
        {"id": r.Interaction_ID, "label": r.type, "response": r.LLM_Generated_Response,
         "claims": [(c.attribute, c.value) for c in r.claims], "verdicts": r.verdicts}
        for r in dis.head(12).itertuples()]
    out["disagreement_by_type"] = dis.type.value_counts().to_dict()
    # HRS distribution by label
    out["hrs_by_type"] = df.groupby("type").hrs.describe()[["mean", "50%", "min", "max"]].round(2).to_dict(orient="index")
    return out


# --------------------------------------------------------------------------- pipelines
def build(n: int, docs: dict, picker) -> AHAFPipeline:
    reg = Registry()
    led = Ledger(reg)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i

    fams = FAMILIES[:n] if n <= 3 else FAMILIES + ["normalized"]
    gens = [CallableGenerator(f"slot-{k}", (lambda k: lambda req, ctx: picker(req.request_id, k))(k)) for k in range(n)]
    evs = [Evaluator(ident(f"evaluator-{k + 1}", "evaluator"), family=fams[k]) for k in range(n)]
    aps = [PolicyApprover(ident(f"approver-{k + 1}", "approver"), max_hrs=40.0) for k in range(n)]
    vfs = [Verifier(ident(f"verifier-{k + 1}", "verifier"), max_hrs=40.0) for k in range(n)]
    from ahaf.pipeline import AHAFConfig
    cfg = AHAFConfig(require_distinct_evaluator_families=n <= 3)
    return AHAFPipeline(DatasetGrounding(docs), gens, evs, aps, vfs, led, config=cfg)


def experiment_b(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    docs = {r.Interaction_ID: r.doc for r in df.itertuples()}
    resp = {r.Interaction_ID: Response(r.LLM_Model_Name, r.LLM_Generated_Response, r.claims) for r in df.itertuples()}
    pipe = build(1, docs, lambda rid, k: resp[rid])
    status = []
    for r in df.itertuples():
        d = pipe.run(Request(r.Interaction_ID, r.User_Prompt, "kaggle-rag", "benchmark"))
        status.append(d.status.value)
    df["status_n1"] = status
    ok, problems = pipe.ledger.verify_chain()
    rel = df[df.status_n1 == Status.RELEASED.value]
    out = {
        "requests": len(df), "released": len(rel), "release_rate": len(rel) / len(df),
        "status_counts": df.status_n1.value_counts().to_dict(),
        "raw_hallucination_rate": df.Is_Hallucination.mean(),
        "hallucination_rate_among_released": rel.Is_Hallucination.mean() if len(rel) else None,
        "hallucinated_answers_released": int(rel.Is_Hallucination.sum()),
        "faithful_answers_blocked": int(((df.status_n1 != "RELEASED") & (df.Is_Hallucination == 0)).sum()),
        "by_model": {m: {"raw_rate": g.Is_Hallucination.mean(),
                         "release_rate": (g.status_n1 == "RELEASED").mean(),
                         "rate_among_released": g[g.status_n1 == "RELEASED"].Is_Hallucination.mean()}
                     for m, g in df.groupby("LLM_Model_Name")},
        "ledger_blocks": len(pipe.ledger.blocks), "ledger_valid": ok, "ledger_problems": problems[:5],
    }
    return out, df


def experiment_c(df: pd.DataFrame) -> dict:
    groups = []
    for (ctx, prompt), g in df.groupby(["Provided_Context", "User_Prompt"], sort=False):
        g = g.drop_duplicates("LLM_Model_Name")
        if len(g) >= 2:
            groups.append(g.sort_values("LLM_Model_Name"))
    by_n = defaultdict(list)
    for g in groups:
        by_n[len(g)].append(g)
    out = {"groups": len(groups), "groups_by_n": {n: len(v) for n, v in sorted(by_n.items())}, "by_n": {}}
    tot = {"multi_rel": 0, "multi_bad": 0, "single_rel": 0.0, "single_bad": 0.0, "req": 0, "rows": 0,
           "any_faithful": 0}
    for n, gs in sorted(by_n.items()):
        docs, cand = {}, {}
        for i, g in enumerate(gs):
            rid = f"G{n}-{i:05d}"
            docs[rid] = g.iloc[0].doc
            cand[rid] = [Response(r.LLM_Model_Name, r.LLM_Generated_Response, r.claims) for r in g.itertuples()]
        pipe = build(n, docs, lambda rid, k: cand[rid][k])
        m_rel = m_bad = 0
        s_rel = s_bad = 0.0
        any_faithful = 0
        for i, g in enumerate(gs):
            rid = f"G{n}-{i:05d}"
            d = pipe.run(Request(rid, g.iloc[0].User_Prompt, "kaggle-rag", "benchmark"))
            labels = dict(zip(g.LLM_Model_Name, g.Is_Hallucination))
            slot_model = {f"slot-{k}": g.iloc[k].LLM_Model_Name for k in range(n)}
            any_faithful += int((g.Is_Hallucination == 0).any())
            if d.status is Status.RELEASED:
                m_rel += 1
                m_bad += labels[slot_model[d.selected_model]]
            # single-agent baseline on the same requests: each candidate alone, averaged
            s_rel += (g.status_n1 == "RELEASED").mean()
            s_bad += ((g.status_n1 == "RELEASED") & (g.Is_Hallucination == 1)).mean()
        ok, _ = pipe.ledger.verify_chain()
        R = len(gs)
        out["by_n"][n] = {
            "requests": R, "evaluations_per_request": n * n,
            "multi_release_rate": m_rel / R, "multi_hallucinated_release_rate": m_bad / R,
            "multi_rate_among_released": m_bad / m_rel if m_rel else None,
            "single_release_rate": s_rel / R, "single_hallucinated_release_rate": s_bad / R,
            "single_rate_among_released": s_bad / s_rel if s_rel else None,
            "requests_with_a_faithful_candidate": any_faithful / R, "ledger_valid": ok}
        for k, v in (("multi_rel", m_rel), ("multi_bad", m_bad), ("single_rel", s_rel), ("single_bad", s_bad),
                     ("req", R), ("any_faithful", any_faithful)):
            tot[k] += v
    out["all"] = {"requests": tot["req"],
                  "multi_release_rate": tot["multi_rel"] / tot["req"],
                  "multi_rate_among_released": tot["multi_bad"] / tot["multi_rel"],
                  "single_release_rate": tot["single_rel"] / tot["req"],
                  "single_rate_among_released": tot["single_bad"] / tot["single_rel"],
                  "requests_with_a_faithful_candidate": tot["any_faithful"] / tot["req"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load(a.csv)
    res = {"dataset": {"rows": len(df), "hallucination_rate": df.Is_Hallucination.mean(),
                       "types": df.type.value_counts().to_dict(),
                       "models": df.LLM_Model_Name.value_counts().to_dict(),
                       "claims_per_response": df.n_claims.value_counts().sort_index().to_dict()}}
    res["A_detection"] = experiment_a(df)
    res["B_single_agent"], df = experiment_b(df)
    res["C_multi_agent"] = experiment_c(df)
    res["runtime_s"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o)))
    df.drop(columns=["doc", "claims"]).to_csv(out / "row_level_results.csv", index=False)
    print(json.dumps({k: res[k] for k in ("dataset", "runtime_s")}, indent=1, default=str))
    print("A overall:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res["A_detection"]["overall"].items()})
    print("B:", {k: res["B_single_agent"][k] for k in ("release_rate", "raw_hallucination_rate", "hallucination_rate_among_released", "ledger_valid")})
    print("C:", res["C_multi_agent"]["all"])


if __name__ == "__main__":
    main()
