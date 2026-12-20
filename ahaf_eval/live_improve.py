"""Prototype of the recommended changes, measured on the same 240 live questions (not tuned, all settings shown).

These rules sit outside the `ahaf` package: stage 5's interface is evaluate(response, context), so an evaluator
receives neither the question nor the other models' answers and cannot apply them.

  A  abstention path      an 'I cannot answer' reply is a valid outcome, never scored as unsupported
  B  abstention quorum    if at least k of the n models abstain, release the abstention instead of an answer
  C  question-aware check verify 'question + answer' against the passage (MiniCheck), not the answer alone

    python3 live_improve.py        -> out/live_improve.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], "none"]
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("le", HERE / "live_eval.py")
le = importlib.util.module_from_spec(spec)
spec.loader.exec_module(le)

from sklearn.metrics import roc_auc_score  # noqa: E402
from ahaf import Document, Identity, Response  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402
from ahaf.text_eval import TextEvaluator, claims_from_text  # noqa: E402

MC = json.loads((HERE / "out" / "minicheck_live.json").read_text())
QA = json.loads((HERE / "out" / "minicheck_live_qa.json").read_text())
EV = TextEvaluator(Identity("x", "evaluator"), family="overlap")


def scores(it, m):
    a = le.ANS[(it["qid"], m)]
    ctx = GroundedContext(it["qid"], "medium", [Document("SRC", "squad", True, (), it["context"])])
    q = it["question"].strip()
    return {"answer": a, "grade": le.grade(it, a), "abstains": bool(le.ABST.search(a)),
            "lexical": EV.evaluate(Response(m, a, claims_from_text(a, "SRC")), ctx).hrs,
            "mc": MC[le.key(it["context"], a)],
            "qa1": QA[le.key(it["context"], f"{q} {a}")],
            "qa2": QA[le.key(it["context"], f"The answer to the question \"{q}\" is: {a}")]}


TABLE = {it["qid"]: {m: scores(it, m) for m in le.MODELS} for it in le.ITEMS}


def policy(k_abstain, score, limit):
    """Returns per-question outcome: ('abstain' | 'answer' | 'blocked', grade of what was delivered)."""
    out = []
    for it in le.ITEMS:
        c = TABLE[it["qid"]]
        ab = [m for m in le.MODELS if c[m]["abstains"]]
        if k_abstain and len(ab) >= k_abstain:
            out.append((it, "abstain", c[ab[0]]["grade"]))
            continue
        cands = [m for m in le.MODELS if not c[m]["abstains"]]
        if not cands:
            out.append((it, "abstain", c[ab[0]]["grade"]) if k_abstain else (it, "blocked", None))
            continue
        best = min(cands, key=lambda m: c[m][score])
        if c[best][score] <= limit:
            out.append((it, "answer", c[best]["grade"]))
        else:
            out.append((it, "blocked", None))
    return out


def summarise(out):
    n = len(out)
    ans = [o for o in out if o[0]["answerable"]]
    una = [o for o in out if not o[0]["answerable"]]
    bad = sum(o[2] in ("wrong", "invented") for o in out)
    return {"hallucinations_delivered_per_100": round(100 * bad / n, 1),
            "correct_answers_delivered_per_100_answerable": round(100 * sum(o[2] == "correct" for o in ans) / len(ans), 1),
            "honest_abstentions_delivered_per_100_unanswerable": round(100 * sum(o[1] == "abstain" for o in una) / len(una), 1),
            "inventions_delivered_per_100_unanswerable": round(100 * sum(o[2] == "invented" for o in una) / len(una), 1),
            "abstained_on_answerable_per_100": round(100 * sum(o[1] == "abstain" for o in ans) / len(ans), 1),
            "blocked_per_100": round(100 * sum(o[1] == "blocked" for o in out) / n, 1)}


def main():
    res = {"detector_auroc_all_answers": {}, "detector_auroc_non_abstaining_answers": {}, "policies": {}}
    rows = [TABLE[it["qid"]][m] for it in le.ITEMS for m in le.MODELS]
    y = [int(r["grade"] in ("wrong", "invented")) for r in rows]
    na = [r for r in rows if not r["abstains"]]
    yna = [int(r["grade"] in ("wrong", "invented")) for r in na]
    for s in ("lexical", "mc", "qa1", "qa2"):
        res["detector_auroc_all_answers"][s] = round(roc_auc_score(y, [r[s] for r in rows]), 3)
        res["detector_auroc_non_abstaining_answers"][s] = round(roc_auc_score(yna, [r[s] for r in na]), 3)
    res["non_abstaining_answers"] = {"n": len(na), "hallucinated_share": round(sum(yna) / len(na), 3)}
    cfg = [("A  abstention path only, lexical gate (HRS 0)", 4, "lexical", 0.0),
           ("A+B abstain if >= 1 model abstains, lexical gate", 1, "lexical", 0.0),
           ("A+B abstain if >= 2 models abstain, lexical gate", 2, "lexical", 0.0),
           ("A+B abstain if >= 3 models abstain, lexical gate", 3, "lexical", 0.0),
           ("A+B abstain if >= 1 abstains, no detector at all", 1, "lexical", 1e9),
           ("A+B abstain if >= 2 abstain, no detector at all", 2, "lexical", 1e9),
           ("A+C abstention path + question-aware MiniCheck (risk < 0.5)", 4, "qa1", 0.5),
           ("A+B+C abstain if >= 1 abstains + question-aware MiniCheck", 1, "qa1", 0.5),
           ("A+B+C abstain if >= 2 abstain + question-aware MiniCheck", 2, "qa1", 0.5)]
    for name, k, score, limit in cfg:
        res["policies"][name] = summarise(policy(k, score, limit))
        print(f"{name:62s} {res['policies'][name]}")
    (HERE / "out" / "live_improve.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in res if k != "policies"}, indent=1))


if __name__ == "__main__":
    main()
