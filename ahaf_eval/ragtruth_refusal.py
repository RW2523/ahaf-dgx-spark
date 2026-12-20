"""Regression check of the refusal outcome on RAGTruth (patched package, the authors' gate and calibration).

RAGTruth is the case the refusal rule was not designed on: six models of unequal quality and mostly answerable
questions. The authors' six-model gate is run with the refusal option off, with rule 'one' and with rule 'majority'.

    python3 ragtruth_refusal.py            -> out/ragtruth_refusal.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))

from experiments.ragtruth import run_ragtruth as rr  # noqa: E402
from ahaf import AbstentionDetector, AHAFPipeline, hrs  # noqa: E402
from ahaf.calibration import calibrate_bands, fit_weights  # noqa: E402

RULE = [None]
LOG = []
_init, _run = AHAFPipeline.__init__, AHAFPipeline.run


def init(self, *a, **k):
    _init(self, *a, **k)
    if RULE[0] is not None:
        self.config.abstention_detector = AbstentionDetector()
        self.config.abstention_rule = RULE[0]


def run(self, req):
    d = _run(self, req)
    LOG.append({"n": self.n, "source": req.request_id, "status": d.status.value, "selected": d.selected_model,
                "abstentions": list(d.abstentions)})
    return d


AHAFPipeline.__init__, AHAFPipeline.run = init, run


def main():
    names = ["number", "entity", "overlap"]
    rows = rr.load(HERE / "data" / "RAGTruth" / "dataset")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    evs = rr.make_evaluators(names, "det")
    comp_tr = rr.components(train, evs)
    ytr = np.array([r["y"] for r in train])
    fit = fit_weights(np.array([[c[1].G, c[1].F, c[1].Q, c[1].C] for c in comp_tr]), ytr)
    bands = calibrate_bands(np.array([hrs(c[1], fit.weights) for c in comp_tr]), ytr)
    limit = max(next(u for u, l in bands if l.value == "Moderate"), 0.0)
    models = sorted({r["model"] for r in test})
    by = defaultdict(dict)
    for r in test:
        by[r["source_id"]][r["model"]] = r
    task = {s: next(iter(d.values()))["task"] for s, d in by.items()}
    gpt4 = next(m for m in models if m.startswith("gpt-4"))
    det = AbstentionDetector()

    out = {"refusals_in_test_answers": {
        t: {"answers": sum(r["task"] == t for r in test),
            "read_as_refusal": sum(r["task"] == t and det.is_abstention(r["response"]) for r in test),
            "of_those_labelled_hallucinated": sum(r["task"] == t and det.is_abstention(r["response"]) and r["y"] for r in test)}
        for t in ("QA", "Summary", "Data2txt")}, "gate": {}}
    for rule in (None, "one", "majority"):
        RULE[0] = rule
        LOG.clear()
        rr.gate(test, names, fit.weights, bands, limit, 6)
        multi = [x for x in LOG if x["n"] == 6]
        entry = {}
        for t in ("all", "QA", "Summary", "Data2txt"):
            ms = [x for x in multi if t == "all" or task[x["source"]] == t]
            rel = [x for x in ms if x["status"] == "RELEASED"]
            ref = [x for x in ms if x["status"] == "RELEASED_ABSTENTION"]
            bad = sum(by[x["source"]][models[int(x["selected"].split("-")[1])]]["y"] for x in rel)
            g4 = [by[x["source"]][gpt4] for x in ref]
            entry[t] = {"sources": len(ms), "answers_released": len(rel), "hallucinated_among_released": bad,
                        "refusals_released": len(ref),
                        "refusals_where_gpt4_answer_is_labelled_faithful": sum(
                            (not det.is_abstention(r["response"])) and not r["y"] for r in g4),
                        "status": dict(Counter(x["status"] for x in ms))}
        out["gate"][str(rule)] = entry
        e = entry["all"]
        print(f"refusal rule {str(rule):9s} answers released {e['answers_released']} ({e['hallucinated_among_released']} hallucinated), "
              f"refusals released {e['refusals_released']} (GPT-4 answer labelled faithful in "
              f"{e['refusals_where_gpt4_answer_is_labelled_faithful']})")
    (HERE / "out" / "ragtruth_refusal.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["refusals_in_test_answers"]))
    print(json.dumps({k: v["QA"] for k, v in out["gate"].items()}, indent=1))


if __name__ == "__main__":
    main()
