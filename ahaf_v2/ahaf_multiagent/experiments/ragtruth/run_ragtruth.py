"""Real-data test of AHAF on RAGTruth (Niu et al., ACL 2024; human span-level labels on answers from six LLMs).

Data: https://github.com/ParticleMedia/RAGTruth  (dataset/response.jsonl, dataset/source_info.jsonl)
Every test source was answered by all six models, which gives a natural multi-agent request (n = 6).

  1  Detection: each evaluator family alone versus the stage-5 ensemble (median HRS of the families).
  2  Calibration (Section V-E-2): weights and band limits fitted on the TRAIN split, applied to TEST.
  3  Release gate on TEST: each model alone (n = 1) versus the multi-agent configuration (n = 6).

    python experiments/ragtruth/run_ragtruth.py --data DIR [--detectors number,entity,overlap[,minicheck,summac]]

Default detectors are the model-free text families, so the script runs anywhere. Add minicheck / summac (pip
packages, local models) to test the validated detectors of the paper inside AHAF.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ahaf import (AHAFConfig, AHAFPipeline, CallableGenerator, Document, Identity, Ledger, Registry,  # noqa: E402
                  Request, Response, Status, Verdict, hrs, risk_level)
from ahaf.agents import PolicyApprover, Verifier  # noqa: E402
from ahaf.calibration import band_report, calibrate_bands, fit_weights  # noqa: E402
from ahaf.hrs import DEFAULT_BANDS  # noqa: E402
from ahaf.records import GroundedContext, HRSComponents  # noqa: E402
from ahaf.text_eval import TextEvaluator, claims_from_text, to_text  # noqa: E402


def load(data: Path):
    src = {}
    for line in open(data / "source_info.jsonl", encoding="utf-8"):
        s = json.loads(line)
        info = s["source_info"]
        if s["task_type"] == "QA" and isinstance(info, dict):
            text = f"Question: {info.get('question', '')}\n{info.get('passages', '')}"
        else:
            text = to_text(info)
        src[s["source_id"]] = (s["task_type"], text)
    rows = []
    for line in open(data / "response.jsonl", encoding="utf-8"):
        r = json.loads(line)
        task, text = src[r["source_id"]]
        rows.append({"id": r["id"], "source_id": r["source_id"], "model": r["model"], "split": r["split"],
                     "task": task, "context": text, "response": r["response"], "y": int(bool(r["labels"]))})
    return rows


def make_evaluators(names: list[str], prefix: str, reg: Registry | None = None):
    evs = []
    for i, n in enumerate(names):
        ident = Identity(f"{prefix}-{i + 1}-{n}", "evaluator")
        if reg:
            reg.register(ident)
        if n in ("number", "entity", "overlap"):
            evs.append(TextEvaluator(ident, family=n))
        else:
            from ahaf.detectors import ResponseLevelEvaluator, minicheck_scorer, summac_scorer
            scorer = {"minicheck": minicheck_scorer, "summac": summac_scorer}[n]()
            evs.append(ResponseLevelEvaluator(ident, family=n, scorer=scorer))
    return evs


def components(rows, evaluators):
    """Per response: each family's Evaluation, plus the median components across families."""
    out = []
    for r in rows:
        ctx = GroundedContext(r["id"], "medium", [Document("SRC", "source", True, (), r["context"])])
        resp = Response(r["model"], r["response"], claims_from_text(r["response"], "SRC"))
        evs = [e.evaluate(resp, ctx) for e in evaluators]
        med = HRSComponents(*(statistics.median(getattr(e.components, k) for e in evs) for k in "GFQC"))
        out.append((evs, med))
    return out


def detection(rows, comp, names):
    y = np.array([r["y"] for r in rows])
    res = {}
    for i, n in enumerate(names):
        s = np.array([c[0][i].hrs for c in comp])
        p = np.array([int(any(v is not Verdict.SUPPORT for v in c[0][i].verdicts) or not c[0][i].verdicts) for c in comp])
        res[n] = {"auroc": roc_auc_score(y, s), "f1": f1_score(y, p), "precision": precision_score(y, p),
                  "recall": recall_score(y, p)}
    med = np.array([statistics.median(e.hrs for e in c[0]) for c in comp])
    cons = []
    for c in comp:
        k = len(c[0][0].verdicts)
        flags = [Counter(e.verdicts[i] for e in c[0]).most_common(1)[0][0] for i in range(k)]
        cons.append(int(not flags or any(v is not Verdict.SUPPORT for v in flags)))
    cons = np.array(cons)
    res["AHAF ensemble (median HRS, consensus)"] = {"auroc": roc_auc_score(y, med), "f1": f1_score(y, cons),
                                                    "precision": precision_score(y, cons),
                                                    "recall": recall_score(y, cons)}
    return res, med


def gate(rows_test, names, weights, bands, limit, n_models):
    """Run the full pipeline: every model alone (n = 1) and all six together (n = 6)."""
    by_src = defaultdict(dict)
    for r in rows_test:
        by_src[r["source_id"]][r["model"]] = r
    models = sorted({r["model"] for r in rows_test})
    srcs = sorted(s for s, d in by_src.items() if len(d) == len(models))

    def pipeline(n, docs, pick):
        reg = Registry()
        led = Ledger(reg)
        fam = [names[k % len(names)] for k in range(n)]
        evs = make_evaluators(fam, "ev", reg)
        for e in evs:
            e.weights = dict(weights)
        def ident(name, role):
            i = Identity(name, role)
            reg.register(i)
            return i
        aps = [PolicyApprover(ident(f"approver-{k}", "approver"), max_hrs=limit) for k in range(n)]
        vfs = []
        for k in range(n):
            vi = ident(f"verifier-{k}", "verifier")
            chk = TextEvaluator(vi, family=names[k % len(names)] if names[k % len(names)] in ("number", "entity", "overlap") else "overlap")
            chk.weights = dict(weights)
            vfs.append(Verifier(vi, max_hrs=limit, checker=chk))
        gens = [CallableGenerator(f"slot-{k}", (lambda k: lambda req, ctx: pick(req.request_id, k))(k)) for k in range(n)]

        class G:
            agent_id = "ragtruth-grounding"
            def ground(self, req):
                return GroundedContext(req.request_id, "medium", [docs[req.request_id]])
        cfg = AHAFConfig(require_distinct_evaluator_families=False, bands=bands)
        return AHAFPipeline(G(), gens, evs, aps, vfs, led, config=cfg)

    def resp(r):
        return Response(r["model"], r["response"], claims_from_text(r["response"], "SRC"))

    docs = {s: Document("SRC", "source", True, (), next(iter(by_src[s].values()))["context"]) for s in srcs}
    out = {"sources": len(srcs), "single": {}, "multi": {}}
    for m in models:
        p = pipeline(1, docs, lambda rid, k, m=m: resp(by_src[rid][m]))
        rel = bad = 0
        per = []
        for s in srcs:
            d = p.run(Request(s, "", "ragtruth", "test"))
            ok = d.status is Status.RELEASED
            per.append((int(ok), int(ok and by_src[s][m]["y"])))
            if ok:
                rel += 1
                bad += by_src[s][m]["y"]
        out.setdefault("_per_source", {})[m] = per
        out["single"][m] = {"raw_rate": float(np.mean([by_src[s][m]["y"] for s in srcs])),
                            "release_rate": rel / len(srcs), "rate_among_released": bad / rel if rel else None,
                            "ledger_valid": p.ledger.verify_chain()[0]}
    p = pipeline(len(models), docs, lambda rid, k: resp(by_src[rid][models[k]]))
    rel = bad = 0
    chosen = Counter()
    per = []
    for s in srcs:
        d = p.run(Request(s, "", "ragtruth", "test"))
        if d.status is Status.RELEASED:
            rel += 1
            m = models[int(d.selected_model.split("-")[1])]
            chosen[m] += 1
            bad += by_src[s][m]["y"]
            per.append((1, by_src[s][m]["y"]))
        else:
            per.append((0, 0))
    out["_per_source"]["MULTI"] = per
    any_ok = float(np.mean([any(by_src[s][m]["y"] == 0 for m in models) for s in srcs]))
    out["multi"] = {"n": len(models), "release_rate": rel / len(srcs), "rate_among_released": bad / rel if rel else None,
                    "selected_models": dict(chosen), "sources_with_a_faithful_answer": any_ok,
                    "ledger_valid": p.ledger.verify_chain()[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--detectors", default="number,entity,overlap")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    a = ap.parse_args()
    t0 = time.time()
    names = a.detectors.split(",")
    rows = load(a.data)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    evs = make_evaluators(names, "det")
    comp_tr, comp_te = components(train, evs), components(test, evs)

    res = {"data": {"train": len(train), "test": len(test),
                    "test_hallucination_rate": float(np.mean([r["y"] for r in test])),
                    "test_rate_by_model": {m: float(np.mean([r["y"] for r in test if r["model"] == m]))
                                           for m in sorted({r["model"] for r in test})}},
           "detectors": names}
    det, med_te = detection(test, comp_te, names)
    res["detection_test"] = det
    res["detection_test_by_task"] = {}
    for t in ("QA", "Summary", "Data2txt"):
        idx = [i for i, r in enumerate(test) if r["task"] == t]
        res["detection_test_by_task"][t] = detection([test[i] for i in idx], [comp_te[i] for i in idx], names)[0]

    # calibration on TRAIN, evaluation on TEST
    Xtr = np.array([[c[1].G, c[1].F, c[1].Q, c[1].C] for c in comp_tr])
    ytr = np.array([r["y"] for r in train])
    fit = fit_weights(Xtr, ytr)
    score_tr = np.array([hrs(c[1], fit.weights) for c in comp_tr])
    bands = calibrate_bands(score_tr, ytr)
    Xte_default = np.array([hrs(c[1]) for c in comp_te])
    Xte_cal = np.array([hrs(c[1], fit.weights) for c in comp_te])
    yte = np.array([r["y"] for r in test])
    res["calibration"] = {
        "weights_default": {"G": .4, "F": .3, "Q": .2, "C": .1}, "weights_fitted_on_train": fit.weights,
        "test_auroc_default_weights": roc_auc_score(yte, Xte_default),
        "test_auroc_calibrated_weights": roc_auc_score(yte, Xte_cal),
        "bands_fitted_on_train": [(u, l.value) for u, l in bands],
        "test_band_report_default_bands": band_report(Xte_default, yte, DEFAULT_BANDS),
        "test_band_report_calibrated_bands": band_report(Xte_cal, yte, bands)}
    limit = next(u for u, l in bands if l.value == "Moderate")     # approve only up to the <=5% band (train)
    res["gate_policy"] = {"approver_and_verifier_hrs_limit": limit, "weights": fit.weights}
    res["gate_test"] = gate(test, names, fit.weights, bands, max(limit, 0.0), 6)
    # paired bootstrap over sources: multi-agent versus each single model
    per = res["gate_test"].pop("_per_source")
    rng = np.random.default_rng(0)
    M = np.array(per["MULTI"])
    boot = {}
    for m, v in per.items():
        if m == "MULTI":
            continue
        S = np.array(v)
        d_rel, d_bad = [], []
        for _ in range(2000):
            i = rng.integers(0, len(M), len(M))
            d_rel.append(M[i, 0].mean() - S[i, 0].mean())
            d_bad.append(M[i, 1].sum() / max(M[i, 0].sum(), 1) - S[i, 1].sum() / max(S[i, 0].sum(), 1))
        boot[m] = {"release_rate_difference_95ci": [float(np.percentile(d_rel, 2.5)), float(np.percentile(d_rel, 97.5))],
                   "residual_rate_difference_95ci": [float(np.percentile(d_bad, 2.5)), float(np.percentile(d_bad, 97.5))]}
    res["gate_test"]["multi_minus_single_bootstrap"] = boot
    res["runtime_s"] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
