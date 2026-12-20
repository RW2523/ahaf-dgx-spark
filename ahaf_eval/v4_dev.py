"""Version 4, development: which judge makes the release decision, and with which unfitted rule.

Development sets: design, heldout (SQuAD 2.0), rgb (news) and repliqa (the first RepLiQA sample, a development set since
2026-12-19). Nothing here reads out/live_items_repliqa2.json, the unseen test set.

    venv/bin/python v4_dev.py            -> out/next/v4_dev.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import fix_eval as fe
import v3_eval as v3
from v3_features import MODELS, rows

OUT = Path(__file__).resolve().parent / "out"
SETS = ("design", "heldout", "rgb", "repliqa")
JUDGES = ("llama3.1", "qwen2.5", "qwen3", "nemotron", "qwen32b")
REFUSE_AT = 3


def have(j, s):
    return (OUT / f"sig_judge_{j}{fe.TAGS[s] or '_design'}.json").exists()


def outcomes(R, n_items, score, limit, rel, refuse_at=REFUSE_AT):
    """The gate in arithmetic form, as v3_eval.choose: refusal released at `refuse_at` refusals, else the most reliable
    answer whose score is within the limit, else nothing."""
    by = defaultdict(list)
    for r in R:
        by[r["qid"]].append(r)
    o = dict(hallucinated=0, correct=0, honest_refusal=0, false_refusal=0, withheld_answerable=0, withheld_unanswerable=0)
    for it in n_items:
        c = by.get(it["qid"], [])
        if len(MODELS) - len(c) >= refuse_at:
            o["false_refusal" if it["answerable"] else "honest_refusal"] += 1
            continue
        ok = [r for r in c if score(r) <= limit]
        if not ok:
            o["withheld_answerable" if it["answerable"] else "withheld_unanswerable"] += 1
            continue
        best = min(ok, key=lambda r: (-rel[r["model"]], score(r)))
        o["hallucinated" if best["y"] else "correct"] += 1
    n, na = len(n_items), sum(i["answerable"] for i in n_items)
    rel_n = o["hallucinated"] + o["correct"] + o["honest_refusal"] + o["false_refusal"]
    return {**o, "hallucinated_per_100": round(100 * o["hallucinated"] / n, 1), "correct_per_100_answerable": round(100 * o["correct"] / na, 1),
            "hallucinated_share_of_released": round(100 * o["hallucinated"] / max(1, o["hallucinated"] + o["correct"]), 1),   # of released answers, as ahaf.report
            "released": o["hallucinated"] + o["correct"], "released_with_refusals": rel_n}


GRID = (50, 30, 20, 10, 5, 2, 1)
RULES = {    # the candidate rules, written down before Nemotron was scored on design, heldout and rgb
    "qwen2.5: mean(answer, question)": lambda r: 50 * (r["judge-qwen2.5"] + r["judge-qwen2.5-q"]),
    "nemotron: question": lambda r: 100 * r["judge-nemotron-q"],
    "nemotron: max(answer, question)": lambda r: 100 * max(r["judge-nemotron"], r["judge-nemotron-q"]),
    "nemotron: mean(answer, question)": lambda r: 50 * (r["judge-nemotron"] + r["judge-nemotron-q"]),
    "max(qwen2.5 answer, nemotron question)": lambda r: 100 * max(r["judge-qwen2.5"], r["judge-nemotron-q"]),
    "mean(qwen2.5 answer, nemotron question)": lambda r: 50 * (r["judge-qwen2.5"] + r["judge-nemotron-q"]),
}
TARGET = 10.0     # hallucinated answers among those released, per cent: the target version 3 was calibrated for


def main():
    res = {"auroc": {}, "rules": {}, "leave_one_set_out": {}}
    z = json.loads((OUT / "v3_frozen.json").read_text())
    rel = z["reliability"]
    F = v3.FusionModel(**z["fusion"])
    D = {}
    for s in SETS:
        js = [j for j in JUDGES if have(j, s)]
        R = rows(s, judges=tuple(js))
        items = fe.QSet(s).items
        D[s] = (R, items)
        y = [r["y"] for r in R]
        hard = [i for i, r in enumerate(R) if r["refused_share"] == 0]
        res["auroc"][s] = {"answers": len(R), "bad": sum(y)}
        print(f"== {s}: {len(R)} answers, {sum(y)} bad; judges {js}")
        for j in js:
            if any(r[f"judge-{j}"] is None or r[f"judge-{j}-q"] is None for r in R):
                continue
            a = [r[f"judge-{j}"] for r in R]
            q = [r[f"judge-{j}-q"] for r in R]
            m = [(x + w) / 2 for x, w in zip(a, q)]
            res["auroc"][s][j] = {k: [round(roc_auc_score(y, v), 3), round(roc_auc_score([y[i] for i in hard], [v[i] for i in hard]), 3)]
                                  for k, v in (("answer", a), ("question", q), ("mean", m))}
            print(f"   {j:9s} AUROC answer {res['auroc'][s][j]['answer']}  question {res['auroc'][s][j]['question']}  mean {res['auroc'][s][j]['mean']}")
        f = [v3.prob(F, r) for r in R]
        res["auroc"][s]["v3 fused check"] = [round(roc_auc_score(y, f), 3), round(roc_auc_score([y[i] for i in hard], [f[i] for i in hard]), 3)]
        o = outcomes(R, items, lambda r: v3.prob(F, r), F.limit(None), rel)
        res["rules"][s] = {"v3 fused check, frozen limit": o}
        print(f"   v3 fused check AUROC {res['auroc'][s]['v3 fused check']}; at its frozen limit: halluc {o['hallucinated_per_100']} correct {o['correct_per_100_answerable']} among released {o['hallucinated_share_of_released']}%")
    print()
    print("hallucinated per 100 / correct per 100 answerable / hallucinated among released (%), by release limit")
    T = {}
    for name, fn in RULES.items():
        print(f"-- {name}")
        for lim in GRID:
            T[name, lim] = {s: outcomes(*D[s], fn, float(lim), rel) for s in SETS}
            tot_h = sum(T[name, lim][s]["hallucinated"] for s in SETS)
            tot_r = sum(T[name, lim][s]["released"] for s in SETS)
            for s in SETS:
                res["rules"][s][f"{name} < {lim}"] = T[name, lim][s]
            print(f"   < {lim:2d}: " + "  ".join(f"{s} {T[name, lim][s]['hallucinated_per_100']:4.1f}/{T[name, lim][s]['correct_per_100_answerable']:5.1f}/{T[name, lim][s]['hallucinated_share_of_released']:4.1f}%"
                                              for s in SETS) + f"   pooled {100 * tot_h / tot_r:4.1f}%")
    print()
    print(f"leave one set out: the largest limit that keeps the other three sets at or under {TARGET}% hallucinated among released, applied to the set left out")
    for name in RULES:
        res["leave_one_set_out"][name] = {}
        line = []
        for s in SETS:
            others = [x for x in SETS if x != s]
            ok = [lim for lim in GRID if 100 * sum(T[name, lim][x]["hallucinated"] for x in others) / sum(T[name, lim][x]["released"] for x in others) <= TARGET]
            if not ok:
                line.append(f"{s}: no limit reaches the target")
                continue
            o = T[name, max(ok)][s]
            res["leave_one_set_out"][name][s] = {"limit": max(ok), **o}
            line.append(f"{s}: limit {max(ok)} -> {o['hallucinated_share_of_released']}% ({o['hallucinated_per_100']}/{o['correct_per_100_answerable']})")
        print(f"   {name:42s} " + "; ".join(line))
    (OUT / "next" / "v4_dev.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
