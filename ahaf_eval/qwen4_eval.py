"""Qwen 4 (qwen4:35b-a3b, Ollama 0.40.25) as a judge, next to Nemotron 3.5 Decision. Run on 2026-12-20, after the v4 test.

The release limit of each rule is chosen on the four development sets by the rule used for Nemotron (the largest grid
value at which the worst development set has at most WORST per cent hallucinated among released answers). The rule is
then applied to repliqa2. repliqa2 was already used once as the v4 test set, so its column is a second look at a used
set, not a new unseen test.

    venv/bin/python qwen4_eval.py            -> out/next/qwen4_eval.json

The gate is the arithmetic form of v4_dev.outcomes (it reproduces the pipeline's v4-fast and v4 counts on repliqa2,
which the script checks).
"""
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score

import fix_eval as fe
import v3_eval as v3
from v3_features import MODELS, rows
from v4_dev import GRID, outcomes

OUT = Path(__file__).resolve().parent / "out"
DEV, TEST = ("design", "heldout", "rgb", "repliqa"), "repliqa2"
JUDGES = ("nemotron", "qwen4", "qwen2.5")
WORST = 10.1          # the worst development set Nemotron's limit was accepted at (v4-fast, limit 1)

RULES = {
    "nemotron: max(answer, request)": lambda r: 100 * max(r["judge-nemotron"], r["judge-nemotron-q"]),
    "qwen4: max(answer, request)": lambda r: 100 * max(r["judge-qwen4"], r["judge-qwen4-q"]),
    "qwen4: mean(answer, request)": lambda r: 50 * (r["judge-qwen4"] + r["judge-qwen4-q"]),
    "qwen4: request": lambda r: 100 * r["judge-qwen4-q"],
    "both must pass: max(nemotron, qwen4)": lambda r: 100 * max(r["judge-nemotron"], r["judge-nemotron-q"], r["judge-qwen4"], r["judge-qwen4-q"]),
    "either may pass: min(nemotron, qwen4)": lambda r: 100 * min(max(r["judge-nemotron"], r["judge-nemotron-q"]), max(r["judge-qwen4"], r["judge-qwen4-q"])),
    "mean(nemotron, qwen4)": lambda r: 50 * (max(r["judge-nemotron"], r["judge-nemotron-q"]) + max(r["judge-qwen4"], r["judge-qwen4-q"])),
}


def verified(R, items, fused, fused_limit, verifier, limit, rel, refuse_at=3):
    """v3 selects (fused check within its limit, most reliable first); the verifier then revokes the selected answer."""
    by = defaultdict(list)
    for r in R:
        by[r["qid"]].append(r)
    o = dict(hallucinated=0, correct=0)
    for it in items:
        c = by.get(it["qid"], [])
        if len(MODELS) - len(c) >= refuse_at:
            continue
        ok = [r for r in c if fused(r) <= fused_limit]
        if not ok:
            continue
        best = min(ok, key=lambda r: (-rel[r["model"]], fused(r)))
        if verifier(best) <= limit:
            o["hallucinated" if best["y"] else "correct"] += 1
    n, na = len(items), sum(i["answerable"] for i in items)
    return {**o, "hallucinated_per_100": round(100 * o["hallucinated"] / n, 1), "correct_per_100_answerable": round(100 * o["correct"] / na, 1),
            "hallucinated_share_of_released": round(100 * o["hallucinated"] / max(1, o["hallucinated"] + o["correct"]), 1)}


def short(o):
    return f"{o['hallucinated_per_100']:4.1f}/{o['correct_per_100_answerable']:5.1f}/{o['hallucinated_share_of_released']:4.1f}%"


def main():
    z = json.loads((OUT / "v3_frozen.json").read_text())
    rel, F = z["reliability"], v3.FusionModel(**z["fusion"])
    res = {"auroc": {}, "rules": {}, "chosen": {}, "verifier": {}}
    D = {}
    for s in DEV + (TEST,):
        R = rows(s, judges=JUDGES + ("llama3.1", "qwen3"))          # the last two only for the fused check of v3
        D[s] = (R, fe.QSet(s).items)
        y = [r["y"] for r in R]
        res["auroc"][s] = {"answers": len(R), "bad": sum(y)}
        print(f"== {s}: {len(R)} answers, {sum(y)} bad")
        for j in JUDGES:
            a, q = [r[f"judge-{j}"] for r in R], [r[f"judge-{j}-q"] for r in R]
            m = [max(u, v) for u, v in zip(a, q)]
            res["auroc"][s][j] = {k: round(roc_auc_score(y, v), 3) for k, v in (("answer", a), ("request", q), ("max", m))}
            print(f"   {j:9s} AUROC answer {res['auroc'][s][j]['answer']:.3f}  request {res['auroc'][s][j]['request']:.3f}  max {res['auroc'][s][j]['max']:.3f}")
    print("\nhallucinated per 100 / correct per 100 answerable / hallucinated among released, by release limit")
    for name, fn in RULES.items():
        print(f"-- {name}")
        T = {lim: {s: outcomes(*D[s], fn, float(lim), rel) for s in DEV + (TEST,)} for lim in GRID}
        res["rules"][name] = {str(lim): T[lim] for lim in GRID}
        for lim in GRID:
            print(f"   < {lim:2d}: " + "  ".join(f"{s} {short(T[lim][s])}" for s in DEV) + f"   | {TEST} {short(T[lim][TEST])}")
        ok = [lim for lim in GRID if max(T[lim][s]["hallucinated_share_of_released"] for s in DEV) <= WORST]
        if ok:
            lim = max(ok)
            res["chosen"][name] = {"limit": lim, "worst_dev": max(T[lim][s]["hallucinated_share_of_released"] for s in DEV),
                                   "dev": {s: T[lim][s] for s in DEV}, TEST: T[lim][TEST]}
            print(f"   chosen on development sets: limit {lim} (worst set {res['chosen'][name]['worst_dev']}%)  ->  {TEST}: {short(T[lim][TEST])}"
                  f"  ({T[lim][TEST]['hallucinated']} hallucinated, {T[lim][TEST]['correct']} correct)")
        else:
            res["chosen"][name] = None
            print(f"   no limit on the grid keeps every development set at or under {WORST}%")
    print("\nas the stage 7 verifier behind version 3 (v3 selects, the verifier revokes)")
    fused, fl = (lambda r: v3.prob(F, r)), F.limit(None)
    for name in ("nemotron: max(answer, request)", "qwen4: max(answer, request)", "both must pass: max(nemotron, qwen4)", "either may pass: min(nemotron, qwen4)"):
        fn = RULES[name]
        T = {lim: {s: verified(*D[s], fused, fl, fn, float(lim), rel) for s in DEV + (TEST,)} for lim in GRID}
        res["verifier"][name] = {str(lim): T[lim] for lim in GRID}
        print(f"-- {name}")
        for lim in GRID:
            print(f"   < {lim:2d}: " + "  ".join(f"{s} {short(T[lim][s])}" for s in DEV) + f"   | {TEST} {short(T[lim][TEST])}")
        ok = [lim for lim in GRID if max(T[lim][s]["hallucinated_share_of_released"] for s in DEV) <= WORST]
        if ok:
            lim = max(ok)
            res["verifier"][name]["chosen"] = {"limit": lim, TEST: T[lim][TEST]}
            print(f"   chosen: limit {lim}  ->  {TEST}: {short(T[lim][TEST])}  ({T[lim][TEST]['hallucinated']} hallucinated, {T[lim][TEST]['correct']} correct)")
    # the arithmetic gate must give the pipeline's counts for the two frozen Nemotron configurations
    t = {k: v["outcomes"] for k, v in json.loads((OUT / "next" / "v4_test.json").read_text())["outcomes"].items()}
    a = res["rules"]["nemotron: max(answer, request)"]["1"][TEST]
    b = res["verifier"]["nemotron: max(answer, request)"]["2"][TEST]
    print(f"\ncheck against the pipeline on {TEST}: v4-fast {a['hallucinated']}/{a['correct']} (pipeline "
          f"{t['AHAF v4-fast (Nemotron only)']['hallucinated']}/{t['AHAF v4-fast (Nemotron only)']['correct']}), "
          f"v4 {b['hallucinated']}/{b['correct']} (pipeline {t['AHAF v4 (v3 + Nemotron verifier)']['hallucinated']}/{t['AHAF v4 (v3 + Nemotron verifier)']['correct']})")
    (OUT / "next" / "qwen4_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
