"""RAGTruth with MiniCheck inside AHAF: the experiment the package describes but did not run.

Runs the authors' unmodified experiments/ragtruth/run_ragtruth.py three times on the same data (whole test split,
a 1,200-answer sample of the train split for calibration), with the MiniCheck scorer served from the GPU cache:

    lexical                number, entity, overlap
    lexical+minicheck      number, entity, overlap, minicheck
    minicheck              minicheck only

    python3 ragtruth_minicheck.py          -> out/ragtruth_mc_*/results.json, out/ragtruth_minicheck_summary.json
"""
import contextlib
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
# AHAF_PKG / AHAF_OUT_SUFFIX let the same script run against the patched package (regression check)
PKG = Path(os.environ.get("AHAF_PKG", HERE.parent / "ahaf_src" / "ahaf_multiagent"))
SUFFIX = os.environ.get("AHAF_OUT_SUFFIX", "")
sys.path.insert(0, str(PKG))

import ahaf.detectors as det  # noqa: E402
from experiments.ragtruth import run_ragtruth as rr  # noqa: E402

CACHE = json.loads((HERE / "out" / "minicheck_cache.json").read_text())


def key(context, answer):
    return hashlib.sha1((context + "\x00" + answer).encode("utf-8")).hexdigest()


det.minicheck_scorer = lambda *a, **k: (lambda context, answer: CACHE[key(context, answer)])


def main():
    data = HERE / "data" / "RAGTruth" / "dataset"
    rows = rr.load(data)
    have = [r for r in rows if key(r["context"], r["response"]) in CACHE]
    test = [r for r in have if r["split"] == "test"]
    train = [r for r in have if r["split"] == "train"]
    n_test_all = sum(r["split"] == "test" for r in rows)
    print(f"scored: test {len(test)} of {n_test_all}, train {len(train)}")
    assert len(test) == n_test_all, "test split not fully scored yet"
    keep = {r["id"] for r in test} | {r["id"] for r in train}
    red = HERE / "out" / "ragtruth_reduced"
    red.mkdir(exist_ok=True)
    (red / "source_info.jsonl").write_text((data / "source_info.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    with open(red / "response.jsonl", "w", encoding="utf-8") as f:
        for line in open(data / "response.jsonl", encoding="utf-8"):
            if json.loads(line)["id"] in keep:
                f.write(line)

    summary = {"test_answers": len(test), "train_answers_for_calibration": len(train), "configs": {}}
    for name, dets in [("lexical", "number,entity,overlap"), ("lexical+minicheck", "number,entity,overlap,minicheck"),
                       ("minicheck", "minicheck")]:
        out = HERE / "out" / f"ragtruth_mc_{name.replace('+', '_')}{SUFFIX}"
        sys.argv = ["run_ragtruth.py", "--data", str(red), "--detectors", dets, "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            rr.main()
        r = json.loads((out / "results.json").read_text())
        g = r["gate_test"]
        summary["configs"][name] = {
            "detection_auroc": {k: v["auroc"] for k, v in r["detection_test"].items()},
            "detection_auroc_by_task": {t: {k: v["auroc"] for k, v in d.items()} for t, d in r["detection_test_by_task"].items()},
            "fitted_weights": r["calibration"]["weights_fitted_on_train"],
            "bands": r["calibration"]["bands_fitted_on_train"],
            "calibrated_band_report_test": r["calibration"]["test_band_report_calibrated_bands"],
            "gate_limit": r["gate_policy"]["approver_and_verifier_hrs_limit"],
            "multi": {k: g["multi"][k] for k in ("release_rate", "rate_among_released", "selected_models")},
            "single": {m: {k: v[k] for k in ("raw_rate", "release_rate", "rate_among_released")} for m, v in g["single"].items()}}
        m = summary["configs"][name]["multi"]
        print(f"{name:20s} ensemble AUROC {list(summary['configs'][name]['detection_auroc'].values())[-1]:.3f}  "
              f"limit {summary['configs'][name]['gate_limit']:.2f}  multi released {m['release_rate']:.1%}, "
              f"hallucinated among released {(m['rate_among_released'] or 0):.1%}")

    # ---- direct comparison at matched coverage (no pipeline): pick the candidate with the lowest score, release the
    #      58.0% of sources with the lowest selected score (the coverage of the paper's multi-agent gate)
    by = defaultdict(dict)
    for r in test:
        by[r["source_id"]][r["model"]] = r
    evs = rr.make_evaluators(["number", "entity", "overlap"], "cmp")
    comp = rr.components(test, evs)
    lex = {r["id"]: float(np.median([e.hrs for e in c[0]])) for r, c in zip(test, comp)}
    mc = {r["id"]: CACHE[key(r["context"], r["response"])] for r in test}
    y = np.array([r["y"] for r in test])
    summary["test_auroc"] = {"lexical median HRS": roc_auc_score(y, [lex[r["id"]] for r in test]),
                             "minicheck": roc_auc_score(y, [mc[r["id"]] for r in test])}
    from scipy.stats import rankdata
    fused = rankdata([lex[r["id"]] for r in test]) + rankdata([mc[r["id"]] for r in test])
    summary["test_auroc"]["rank average of lexical and minicheck"] = roc_auc_score(y, fused)
    summary["test_auroc_by_task"] = {}
    for t in ("QA", "Summary", "Data2txt"):
        idx = [r for r in test if r["task"] == t]
        yt = [r["y"] for r in idx]
        summary["test_auroc_by_task"][t] = {"lexical median HRS": roc_auc_score(yt, [lex[r["id"]] for r in idx]),
                                            "minicheck": roc_auc_score(yt, [mc[r["id"]] for r in idx])}

    def matched(score, cover, models=None):
        picks = []
        for s, d in by.items():
            cands = [r for m, r in d.items() if models is None or m in models]
            best = min(cands, key=lambda r: score[r["id"]])
            picks.append((score[best["id"]], best["y"], best["task"]))
        picks.sort(key=lambda p: p[0])
        k = round(cover * len(picks))
        rel = picks[:k]
        return {"released": k, "hallucinated_among_released": float(np.mean([p[1] for p in rel])),
                "released_by_task": {t: sum(p[2] == t for p in rel) for t in ("QA", "Summary", "Data2txt")}}
    summary["matched_coverage"] = {}
    for cover in (0.58, 0.80, 1.0):
        summary["matched_coverage"][f"{cover:.0%}"] = {
            "six models, lowest lexical HRS": matched(lex, cover),
            "six models, lowest MiniCheck risk": matched(mc, cover),
            "GPT-4 only, by MiniCheck risk": matched(mc, cover, {"gpt-4-0613"}),
            "GPT-4 only, by lexical HRS": matched(lex, cover, {"gpt-4-0613"})}
    (HERE / "out" / f"ragtruth_minicheck_summary{SUFFIX}.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("test_auroc", "test_auroc_by_task", "matched_coverage")}, indent=1, default=float))


if __name__ == "__main__":
    main()
