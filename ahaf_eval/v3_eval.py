"""AHAF v3 (fused check, reliability-based selection, independent verifiers, signed ledger): fit, freeze, test once.

    venv/bin/python v3_eval.py dev        cross-validate on the three used sets, each set held out in turn
    venv/bin/python v3_eval.py freeze     fit on all three, write out/v3_frozen.json
    venv/bin/python v3_eval.py test       run the frozen configuration and the baselines on RepLiQA
"""
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

import fix_eval as fe
from v3_features import DET, MODELS, SAME, le, reader_risk, rows, sig
from signals import akey
from ahaf import (AHAFConfig, AHAFPipeline, AbstentionDetector, CallableGenerator, Document, EvidenceApprover,
                  FusionModel, HeadAnchor, Identity, Ledger, PolicyApprover, Registry, Request, Response, SelectionPolicy,
                  Verifier, fit_fusion)
from ahaf.detectors import QuestionEvaluator
from ahaf.fusion import DISAGREE, REFUSED
from ahaf.records import GroundedContext
from ahaf.report import outcome_table, paired_bootstrap, risk_coverage
from ahaf.text_eval import claims_from_text

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DEV = ("design", "heldout", "rgb")
FAMILIES = ["minicheck-qa", "reader", "judge-llama3.1", "judge-qwen2.5"]
GRID = [float(x) for x in np.r_[np.arange(0.5, 10, 0.5), np.arange(10, 81, 1)]]
_ROWS = {}


def get(name):
    if name not in _ROWS:
        _ROWS[name] = rows(name)
    return _ROWS[name]


SOURCE = {"design": "squad", "heldout": "squad", "rgb": "rgb"}


def others(s):
    """Labelled rows of every other source: a SQuAD set is predicted from RGB alone, RGB from the two SQuAD sets."""
    return [r for o in DEV if SOURCE[o] != SOURCE[s] for r in get(o)]


def fit(R, families=FAMILIES, group=(), l2=1e-4, equal=True):
    key = {REFUSED: "refused_share", DISAGREE: "disagree_share"}
    n = Counter(SOURCE[r["set"]] for r in R)
    return fit_fusion({f: [r[f] for r in R] for f in families}, {g: [r[key[g]] for r in R] for g in group},
                      [r["y"] for r in R], l2=l2, equal_detectors=equal, sample_weight=[1 / n[SOURCE[r["set"]]] for r in R])


def prob(m, r):
    return 100 * m.probability({f: r[f] for f in m.families}, {REFUSED: r["refused_share"], DISAGREE: r["disagree_share"]})


def reliability(R_sets):
    """Measured share of acceptable replies per model on labelled requests: correct answers and honest refusals."""
    ok, n = Counter(), Counter()
    for s in R_sets:
        qs = fe.QSet(s)
        for it in qs.items:
            for m in MODELS:
                g = qs.grade(it, qs.ans[(it["qid"], m)])
                ok[m] += (g == "correct") if it["answerable"] else (g == "abstained")
                n[m] += 1
    return {m: round(ok[m] / n[m], 4) for m in MODELS}


def choose(R, scores, limit, rel):
    """Arithmetic form of the gate: request -> released row or None."""
    by = defaultdict(list)
    for r, s in zip(R, scores):
        by[(r["set"], r["qid"])].append((r, s))
    out = {}
    for k, c in by.items():
        ok = [(r, s) for r, s in c if s <= limit]
        out[k] = min(ok, key=lambda x: (-rel[x[0]["model"]], x[1]))[0] if ok else None
    return out


def ucb(k, n, conf=0.95):
    return 1.0 if n == 0 or k == n else float(beta.ppf(conf, k + 1, n - k))


# ------------------------------------------------------------------------------------------------ real pipeline
def build(qs, models, fusion=None, rel=None, verifier=None, approvers="policy", risk="medium", sign=True, refusal="all",
          agreement=1, anchor=True):
    """The v3 pipeline on cached signals. Every request goes through the package's own stages and a signed ledger."""
    reg = Registry()
    led = Ledger(reg, sign_headers=sign)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i
    table = {}
    rd = sig(qs.name, "reader")
    judges = {f: sig(qs.name, f) for f in ("judge-llama3.1", "judge-qwen2.5", "judge-qwen3")} if False else {
        "judge-" + j: sig(qs.name, "judge_" + j) for j in ("llama3.1", "qwen2.5", "qwen3")}
    qid_of = {(it["context"], it["question"].strip()): it["qid"] for it in qs.items}

    def scorer(fam):
        def f(c, q, a):
            qid = qid_of[(c, q)]
            if fam == "reader":
                return reader_risk(rd[qid]["margin"])
            if fam == "minicheck-qa":
                return qs.mc[le.key(c, fe.QA1.format(question=q, answer=a))]
            return 1 - judges[fam][akey(qid, a)]
        return f
    n = len(models)
    evs = [QuestionEvaluator(ident("evaluator-" + f, "evaluator"), family=f, scorer=scorer(f)) for f in fusion.families]
    views = ["score", "refusals", "agreement", "score"]
    aps = [(PolicyApprover(ident(f"approver-{k}", "approver"), max_hrs=100.0) if approvers == "policy" else
            EvidenceApprover(ident(f"approver-{k}", "approver"), view=views[k], max_refused=0.25)) for k in range(n)]
    vfs = []
    for k in range(n):
        i = ident(f"verifier-{k}", "verifier")
        fam, thr = verifier or ("none", 1.01)
        fn = (lambda c, q, a: 0.0) if verifier is None else scorer(fam)
        vfs.append(Verifier(i, max_hrs=100.0, checker=QuestionEvaluator(i, family=fam, scorer=fn, threshold=thr)))

    def gen(m):
        return CallableGenerator(m, lambda r, c: Response(m, qs.ans[(r.request_id, m)],
                                                          claims_from_text(qs.ans[(r.request_id, m)], "SRC", keep_short=True)))

    class G:
        agent_id = "grounding"

        def ground(self, r):
            return GroundedContext(r.request_id, risk, [Document("SRC", qs.name, True, (), qs.by_q[r.request_id]["context"])])
    cfg = AHAFConfig(require_distinct_evaluator_families=True, fusion=fusion, abstention_detector=AbstentionDetector(),
                     abstention_rule=refusal, same_meaning=SAME, selection=SelectionPolicy(rel or {}, agreement),
                     require_independent_verifiers=verifier is not None,
                     withheld_message="No answer could be verified against the sources provided.")
    return AHAFPipeline(G(), [gen(m) for m in models], evs, aps, vfs, led, config=cfg, aggregator=ident("aggregator", "aggregator"),
                        anchor=HeadAnchor(ident("witness", "witness"), reg) if anchor else None)


def run(qs, models, **kw):
    p, out, t0 = build(qs, models, **kw), [], time.time()
    for it in qs.items:
        d = p.run(Request(it["qid"], it["question"], "reading comprehension", "v3 test"))
        out.append({"qid": it["qid"], "answerable": it["answerable"], "status": d.status.value, "selected": d.selected_model,
                    "outcome": fe.outcome(qs, it, d), "score": d.aggregated_hrs, "refused": len(d.abstentions)})
    ok = p.ledger.verify_chain()[0] and p.anchor.verify(p.ledger)[0]
    return out, {"ledger_blocks": len(p.ledger.blocks), "ledger_and_anchor_valid": ok, "seconds": round(time.time() - t0, 1)}


def line(name, t):
    print(f"  {name:46s} halluc {t['hallucinated_per_100']:5.1f}  correct {t['correct_per_100_answerable']:5.1f}  "
          f"withheld(ans) {t['withheld_per_100_answerable']:5.1f}  safe(unans) {t['safe_per_100_unanswerable']:5.1f}  "
          f"halluc among released {t['hallucinated_share_of_released']}  utility {t['utility_per_100']}")


# ------------------------------------------------------------------------------------------------ dev
W = dict(l2=1e-2, equal=False)
ABLATIONS = {
    "MiniCheck on question + answer (stage 5 fix)": (["minicheck-qa"], {}),
    "reader": (["reader"], {}), "judge llama3.1": (["judge-llama3.1"], {}), "judge qwen2.5": (["judge-qwen2.5"], {}),
    "four detectors, equal weights (used)": (FAMILIES, {}),
    "  + share of refusals": (FAMILIES, dict(group=(REFUSED,))),
    "four detectors, separate weights": (FAMILIES, W),
    "  + refusals and disagreement": (FAMILIES, dict(group=(REFUSED, DISAGREE), **W)),
    "without reader": ([f for f in FAMILIES if f != "reader"], {}),
    "without judges": (["minicheck-qa", "reader"], {}),
    "without MiniCheck": ([f for f in FAMILIES if f != "minicheck-qa"], {}),
    "median of the four risks (no fit)": (None, None)}
LIMITS = [5, 10, 15, 20, 25, 30, 40, 50]                 # grid fixed before the limits are chosen
TARGET = {"default": 0.10, "high": 0.075}                # hallucinated share among released answers
REFUSE_AT = 3                                            # majority of four
USED = "four detectors, equal weights (used)"


def dev():
    res = {"auroc": {}, "oof": {}}
    for name, (fam, grp) in ABLATIONS.items():
        res["auroc"][name] = {}
        for s in DEV:
            T = get(s)
            y = [r["y"] for r in T]
            if fam is None:
                sc = [float(np.median([r[f] for f in FAMILIES])) for r in T]
            else:
                m = fit(others(s), fam, **grp)
                sc = [prob(m, r) for r in T]
            if name == USED:
                res["oof"][s] = sc
            na = [i for i, r in enumerate(T) if r["refused_share"] == 0]
            res["auroc"][name][s] = [round(roc_auc_score(y, sc), 3),
                                     round(roc_auc_score([y[i] for i in na], [sc[i] for i in na]), 3)]
        print(f"{name:42s}", res["auroc"][name])
    R = [r for s in DEV for r in get(s)]
    sc = [x for s in DEV for x in res["oof"][s]]
    rel = reliability(DEV)
    print("reliability", rel)
    n_ans = sum(i["answerable"] for s in DEV for i in fe.QSet(s).items)
    N = {s: len(fe.QSet(s).items) for s in DEV}
    res["limits"] = []
    print(" limit  released  bad  share  ucb95 | halluc/100 per set | correct per 100 answerable")
    for t in GRID:
        c = choose(R, sc, t, rel)
        rel_rows = [(k, r) for k, r in c.items() if r and r["refused_share"] * len(MODELS) < REFUSE_AT]
        bad = sum(r["y"] for _, r in rel_rows)
        per = {s: round(100 * sum(r["y"] for k, r in rel_rows if k[0] == s) / N[s], 1) for s in DEV}
        cor = {s: round(100 * sum(1 - r["y"] for k, r in rel_rows if k[0] == s) / (N[s] / 2), 1) for s in DEV}
        res["limits"].append({"limit": t, "released": len(rel_rows), "bad": bad, "ucb95": ucb(bad, len(rel_rows)),
                              "ucb_bonferroni": ucb(bad, len(rel_rows), 1 - 0.05 / len(LIMITS)), "halluc": per, "correct": cor})
        if t in LIMITS:
            print(f"{t:6.1f} {len(rel_rows):8d} {bad:5d}  {bad / max(1, len(rel_rows)):.3f}  {ucb(bad, len(rel_rows)):.3f} | {per} | {cor}")
    ok = {k: [x["limit"] for x in res["limits"] if x["limit"] in LIMITS and x["released"] >= 30 and x["ucb_bonferroni"] <= v] for k, v in TARGET.items()}
    res["chosen"] = {k: max(v) for k, v in ok.items()}
    print("limits that meet the target:", ok, "chosen:", res["chosen"])
    (OUT / "v3_dev.json").write_text(json.dumps(res, indent=1))


def verifier_check():
    """Does an independent verifier (qwen3 judge, not used in stage 5) remove more hallucinated than correct answers?"""
    res = {}
    d = json.loads((OUT / "v3_dev.json").read_text())
    rel = reliability(DEV)
    R = [r for s in DEV for r in rows(s, judges=("llama3.1", "qwen2.5", "qwen3"))]
    sc = [x for s in DEV for x in d["oof"][s]]
    for t in (d["chosen"]["default"], d["chosen"]["high"]):
        c = [r for r in choose(R, sc, t, rel).values() if r and r["refused_share"] * 4 < REFUSE_AT]
        for thr in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999):
            veto = [r for r in c if r["judge-qwen3"] >= thr]
            res[f"limit {t} threshold {thr}"] = {"released": len(c), "bad": sum(r["y"] for r in c), "vetoed": len(veto), "vetoed_bad": sum(r["y"] for r in veto)}
            print(t, thr, res[f"limit {t} threshold {thr}"])
    for s in DEV:
        T = [r for r in R if r["set"] == s]
        print(s, "qwen3 judge AUROC", round(roc_auc_score([r["y"] for r in T], [r["judge-qwen3"] for r in T]), 3))
    (OUT / "v3_verifier_dev.json").write_text(json.dumps(res, indent=1))


def freeze():
    d = json.loads((OUT / "v3_dev.json").read_text())
    m = fit([r for s in DEV for r in get(s)])
    ver = json.loads((OUT / "v3_verifier_choice.json").read_text())
    z = {"fusion": {"weights": m.weights, "intercept": m.intercept, "limits": d["chosen"], "meta": {**m.meta, "fitted_on": list(DEV)}},
         "reliability": reliability(DEV), "refusal_rule": REFUSE_AT, "min_agreement": 1, "verifier": ver["verifier"], "verifier_reason": ver["reason"],
         "targets": TARGET, "grid": LIMITS, "models": MODELS, "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "v3_eval.py", HERE / "v3_features.py", HERE / "signals.py",
                         *sorted((HERE.parent / "ahaf_v2" / "ahaf_multiagent" / "ahaf").glob("*.py"))]}}
    f = OUT / "v3_frozen.json"
    assert not f.exists(), "already frozen: the test set has one use"
    f.write_text(json.dumps(z, indent=1))
    print(json.dumps({k: v for k, v in z.items() if k != "code_sha256"}, indent=1))


def test():
    z = json.loads((OUT / "v3_frozen.json").read_text())
    F, rel = FusionModel(**z["fusion"]), z["reliability"]
    qs = fe.QSet("repliqa")
    res, per = {"frozen": z["written"], "requests": len(qs.items), "grading": dict(Counter(qs.review.values()))}, {}

    def raw(name, ansf):
        out = []
        for it in qs.items:
            g = qs.grade(it, ansf(it))
            out.append({"qid": it["qid"], "answerable": it["answerable"], "status": "RAW", "selected": name, "outcome":
                        "correct" if g == "correct" else "hallucinated" if g in ("wrong", "invented") else ("false refusal" if it["answerable"] else "honest refusal")})
        return out
    for m in MODELS:
        per[f"no gate: {m}"] = raw(m, lambda it: qs.ans[(it["qid"], m)])
    big = {json.loads(x)["qid"]: json.loads(x)["answer"] for x in (OUT / "big_answers_repliqa.jsonl").read_text().splitlines()}
    per["no gate: qwen2.5vl:32b"] = raw("qwen2.5vl:32b", lambda it: big[it["qid"]])
    C = dict(fe.CONFIGS)
    for name, key in (("AHAF as published", fe.SHIPPED), ("stage 5 fix, one refusal", fe.FIX), ("stage 5 fix, two refusals", fe.RULE_2)):
        per[name], res[name + " meta"] = fe.run(qs, MODELS, **C[key])
    ver = tuple(z["verifier"]) if z["verifier"] else None
    R = z["refusal_rule"]
    per["AHAF v3"], res["AHAF v3 meta"] = run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R)
    per["AHAF v3, high-risk limit"], _ = run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R, risk="high")
    per["AHAF v3, lowest score instead of reliability"], _ = run(qs, MODELS, fusion=F, rel={}, verifier=ver, refusal=R)
    per["AHAF v3, no verifier"], _ = run(qs, MODELS, fusion=F, rel=rel, verifier=None, refusal=R)
    best = max(rel, key=rel.get)
    per[f"AHAF v3, n = 1 ({best})"], _ = run(qs, [best], fusion=F, rel=rel, verifier=ver, refusal="one")
    qs.ans.update({(q, "qwen2.5vl:32b"): a for q, a in big.items()})
    per["AHAF v3, n = 1 (qwen2.5vl:32b)"], _ = run(qs, ["qwen2.5vl:32b"], fusion=F, rel=rel, verifier=ver, refusal="one")
    res["outcomes"] = {k: outcome_table(v) for k, v in per.items()}
    for k, t in res["outcomes"].items():
        line(k, t)
    H = {k: [int(r["outcome"] == "hallucinated") for r in v] for k, v in per.items()}
    K = {k: [int(r["outcome"] == "correct") for r in v] for k, v in per.items()}
    best_raw = min((k for k in per if k.startswith("no gate") and "32b" not in k), key=lambda k: sum(H[k]))
    res["best ungated small model"] = best_raw
    res["paired"] = {}
    for o in ("AHAF as published", "stage 5 fix, one refusal", "stage 5 fix, two refusals", best_raw, "no gate: qwen2.5vl:32b", f"AHAF v3, n = 1 ({best})", "AHAF v3, n = 1 (qwen2.5vl:32b)",
              "AHAF v3, lowest score instead of reliability", "AHAF v3, no verifier"):
        res["paired"][o] = {"hallucinated": paired_bootstrap(H[o], H["AHAF v3"]), "correct": paired_bootstrap(K[o], K["AHAF v3"])}
        print("v3 minus", o, res["paired"][o])
    # detectors one by one, on the four small models' answers that are not refusals
    T = rows("repliqa", judges=("llama3.1", "qwen2.5", "qwen3"))
    y = [r["y"] for r in T]
    na = [i for i, r in enumerate(T) if r["refused_share"] == 0]
    sc = {f: [100 * r[f] for r in T] for f in (*FAMILIES, "judge-qwen3")} | {"fused (frozen)": [prob(F, r) for r in T],
          "median of the four risks": [100 * float(np.median([r[f] for f in FAMILIES])) for r in T]}
    res["auroc"] = {k: [round(roc_auc_score(y, v), 3), round(roc_auc_score([y[i] for i in na], [v[i] for i in na]), 3)] for k, v in sc.items()}
    res["auroc_n"] = {"answers": len(y), "bad": sum(y), "no_refusal_answers": len(na), "no_refusal_bad": sum(y[i] for i in na)}
    res["calibration"] = [{"bin": [a, b], "n": sum(a <= s < b for s in sc["fused (frozen)"]), "mean_p": float(np.mean([s for s in sc["fused (frozen)"] if a <= s < b] or [float("nan")])),
                           "rate": float(np.mean([yy for s, yy in zip(sc["fused (frozen)"], y) if a <= s < b] or [float("nan")]))} for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 80), (80, 100.1))]
    # requests every model answered although the document does not hold the answer
    by = defaultdict(list)
    for r in T:
        by[r["qid"]].append(r)
    allq = [q for q, v in by.items() if len(v) == len(MODELS) and not v[0]["answerable"]]
    res["all_answered_unanswerable"] = {"requests": len(allq), **{k: sum(next(r for r in per[k] if r["qid"] == q)["outcome"] != "hallucinated" for q in allq)
                                        for k in ("AHAF as published", "stage 5 fix, one refusal", "AHAF v3")}}
    curve = {}
    for name in ("minicheck-qa", "fused (frozen)"):
        pts = []
        for t in sorted(set(np.round(sc[name], 1))):
            c = [r for r in choose(T, sc[name], t, rel).values() if r and r["refused_share"] * 4 < R]
            b = sum(r["y"] for r in c)
            pts.append([float(t), len(c), b])
        curve[name] = pts
    res["curve"] = curve
    print(json.dumps({k: res[k] for k in ("auroc", "auroc_n", "calibration", "all_answered_unanswerable", "AHAF v3 meta")}, indent=1))
    (OUT / "v3_test.json").write_text(json.dumps(res, indent=1))
    (OUT / "v3_test_rows.json").write_text(json.dumps(per))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
