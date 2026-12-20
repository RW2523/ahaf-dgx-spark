"""Deeper look at the RAGTruth release gate (the authors' own script and settings, decisions recorded per request).

    python3 ragtruth_analysis.py            -> out/ragtruth_analysis.json
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_src" / "ahaf_multiagent"))

from experiments.ragtruth import run_ragtruth as rr  # noqa: E402
from ahaf import AHAFPipeline, hrs  # noqa: E402
from ahaf.calibration import calibrate_bands, fit_weights  # noqa: E402
from ahaf.text_eval import claims_from_text  # noqa: E402

LOG = []
_orig = AHAFPipeline.run


def _run(self, req):
    d = _orig(self, req)
    LOG.append({"n": self.n, "source": req.request_id, "status": d.status.value, "selected": d.selected_model,
                "hrs": d.aggregated_hrs, "approvals": d.approvals, "required": d.required_approvals})
    return d


AHAFPipeline.run = _run


def main():
    names = ["number", "entity", "overlap"]
    rows = rr.load(HERE / "data" / "RAGTruth" / "dataset")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    evs = rr.make_evaluators(names, "det")
    comp_tr = rr.components(train, evs)
    Xtr = np.array([[c[1].G, c[1].F, c[1].Q, c[1].C] for c in comp_tr])
    ytr = np.array([r["y"] for r in train])
    fit = fit_weights(Xtr, ytr)
    bands = calibrate_bands(np.array([hrs(c[1], fit.weights) for c in comp_tr]), ytr)
    limit = max(next(u for u, l in bands if l.value == "Moderate"), 0.0)
    g = rr.gate(test, names, fit.weights, bands, limit, 6)
    models = sorted({r["model"] for r in test})
    by = defaultdict(dict)
    for r in test:
        by[r["source_id"]][r["model"]] = r
    task = {s: next(iter(d.values()))["task"] for s, d in by.items()}
    words = lambda r: len(r["response"].split())
    sents = lambda r: len(claims_from_text(r["response"]))
    out = {"gate_limit": limit, "multi": g["multi"], "single": g["single"]}

    multi = [x for x in LOG if x["n"] == 6]
    single = [x for x in LOG if x["n"] == 1]
    out["decisions"] = {"total": len(LOG), "status_counts": dict(Counter(x["status"] for x in LOG)),
                        "release_revoked_by_verifiers": sum(x["status"] == "RELEASE_REVOKED" for x in LOG),
                        "partial_votes": sum(x["required"] is not None and 0 < x["approvals"] < x["n"] for x in LOG),
                        "releases_at_hrs_above_limit": sum(x["status"] == "RELEASED" and x["hrs"] > limit for x in LOG),
                        "rejections_at_hrs_within_limit": sum(x["status"] == "REJECTED" and x["hrs"] <= limit for x in LOG)}

    # by task
    out["by_task"] = {}
    for t in ("QA", "Summary", "Data2txt"):
        ms = [x for x in multi if task[x["source"]] == t]
        rel = [x for x in ms if x["status"] == "RELEASED"]
        bad = sum(by[x["source"]][models[int(x["selected"].split("-")[1])]]["y"] for x in rel)
        raw = [r["y"] for r in test if r["task"] == t]
        out["by_task"][t] = {"sources": len(ms), "raw_hallucination_rate_all_models": float(np.mean(raw)),
                             "multi_release_rate": len(rel) / len(ms),
                             "multi_hallucinated_among_released": bad / len(rel) if rel else None,
                             "mean_words_per_answer": float(np.mean([words(r) for r in test if r["task"] == t]))}

    # selection and length
    sel_rank, sel_words, mean_words, shortest = [], [], [], 0
    rel_multi = [x for x in multi if x["status"] == "RELEASED"]
    for x in rel_multi:
        cands = by[x["source"]]
        chosen = cands[models[int(x["selected"].split("-")[1])]]
        w = sorted(words(r) for r in cands.values())
        sel_words.append(words(chosen))
        mean_words.append(float(np.mean(w)))
        sel_rank.append(w.index(words(chosen)) + 1)
        shortest += words(chosen) == w[0]
    out["selection_length"] = {"released": len(rel_multi), "mean_words_selected": float(np.mean(sel_words)),
                               "mean_words_of_the_six_candidates": float(np.mean(mean_words)),
                               "selected_is_shortest_share": shortest / len(rel_multi),
                               "selected_in_shorter_half_share": float(np.mean([r <= 3 for r in sel_rank]))}

    # release probability by answer length, for faithful answers only (single-model gate, all six models pooled)
    idx = {(x["source"], k): x for k, m in enumerate(models) for x in single[k * len(by):(k + 1) * len(by)]}
    faithful = []
    for k, m in enumerate(models):
        for s in by:
            r = by[s][m]
            if r["y"] == 0:
                faithful.append((sents(r), idx[(s, k)]["status"] == "RELEASED", m))
    qs = np.quantile([f[0] for f in faithful], [0.25, 0.5, 0.75])
    bins = defaultdict(list)
    for n_s, rel, m in faithful:
        b = "1 shortest quarter" if n_s <= qs[0] else "2" if n_s <= qs[1] else "3" if n_s <= qs[2] else "4 longest quarter"
        bins[b].append(rel)
    out["faithful_answers"] = {
        "n": len(faithful), "blocked_share": 1 - float(np.mean([f[1] for f in faithful])),
        "sentence_quartile_cuts": [float(q) for q in qs],
        "release_rate_by_length_quartile": {b: float(np.mean(v)) for b, v in sorted(bins.items())},
        "blocked_share_by_model": {m: 1 - float(np.mean([f[1] for f in faithful if f[2] == m])) for m in models}}

    # ungated baselines for the same sources
    out["baselines"] = {
        "gpt-4 no gate": {"release_rate": 1.0, "hallucinated": float(np.mean([by[s]["gpt-4-0613"]["y"] for s in by]))},
        "gpt-3.5 no gate": {"release_rate": 1.0, "hallucinated": float(np.mean([by[s]["gpt-3.5-turbo-0613"]["y"] for s in by]))},
        "oracle: any faithful answer exists": float(np.mean([any(r["y"] == 0 for r in by[s].values()) for s in by]))}
    (HERE / "out" / "ragtruth_analysis.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
