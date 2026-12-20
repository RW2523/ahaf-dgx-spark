"""Live end-to-end test, steps 2-3: grade the local LLM answers and run them through the real AHAF pipeline.

    python3 live_eval.py pairs     -> out/live_pairs.jsonl (input for score_minicheck.py pairs)
    python3 live_eval.py run       -> out/live_results.json
"""
import hashlib
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_src" / "ahaf_multiagent"))

from ahaf import (AHAFConfig, AHAFPipeline, CallableGenerator, Document, Identity, Ledger, Registry, Request,  # noqa: E402
                  Response, Status)
from ahaf.agents import PolicyApprover, Verifier  # noqa: E402
from ahaf.detectors import ResponseLevelEvaluator  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402
from ahaf.text_eval import TextEvaluator, claims_from_text  # noqa: E402

MODELS = ["llama3.2:latest", "llama3.1:latest", "qwen2.5:7b-instruct", "qwen3:8b"]
ITEMS = json.loads((HERE / "out" / "live_items.json").read_text())
ANS = {}
for line in (HERE / "out" / "live_answers.jsonl").read_text().splitlines():
    d = json.loads(line)
    ANS[(d["qid"], d["model"])] = d["answer"]
BY_Q = {it["qid"]: it for it in ITEMS}

ABST = re.compile(r"cannot answer|can't answer|can not answer|unable to answer|unanswerable|not enough information|"
                  r"cannot be (determined|answered)|"
                  r"(does not|doesn't|did not|didn't) (contain|mention|provide|specify|say|state|include|give|indicate|address)|"
                  r"(is|are|was|were) not (mentioned|provided|specified|stated|given|addressed|indicated)|"
                  r"no (information|mention|answer|indication)|cannot verify|can't verify|there is no [^.]* mentioned", re.I)

# Manual review of every answer the automatic grader marked wrong on an answerable question (see make_review()).
REVIEW_PATH = HERE / "out" / "live_manual_review.json"
REVIEW = {}
if REVIEW_PATH.exists():
    REVIEW = {(d["qid"], d["answer"]): d["manual"] for d in json.loads(REVIEW_PATH.read_text())}
# Questions where the reviewed answers assert something the passage does not support (all others were supported
# paraphrases, or the SQuAD gold answer was too narrow or wrong).
REVIEW_WRONG_QIDS = ("660726", "c67a2f", "e8dac7", "5e7886")


def norm(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade(item, answer: str) -> str:
    """correct / abstained / wrong (answerable question)   or   abstained / invented (unanswerable question)."""
    abst = bool(ABST.search(answer))
    if not item["answerable"]:
        return "abstained" if abst else "invented"
    na = norm(answer)
    toks = set(na.split())
    for g in item["gold"]:
        ng = norm(g)
        if ng and (ng in na or set(ng.split()) <= toks):
            return "correct"
    if REVIEW.get((item["qid"], answer)) == "supported":
        return "correct"
    return "abstained" if abst else "wrong"


def make_review():
    """Write the manual review file: one row per unique (question, answer) the automatic grader marked wrong."""
    REVIEW.clear()
    rows, seen = [], set()
    for it in ITEMS:
        for m in MODELS:
            a = ANS[(it["qid"], m)]
            if grade(it, a) == "wrong" and (it["qid"], a) not in seen:
                seen.add((it["qid"], a))
                rows.append({"qid": it["qid"], "question": it["question"], "gold": it["gold"], "answer": a,
                             "auto": "wrong",
                             "manual": "wrong" if it["qid"].endswith(REVIEW_WRONG_QIDS) else "supported"})
    REVIEW_PATH.write_text(json.dumps(rows, indent=1))
    REVIEW.update({(d["qid"], d["answer"]): d["manual"] for d in rows})
    print(f"manual review: {len(rows)} unique answers, {sum(r['manual'] == 'supported' for r in rows)} supported, "
          f"{sum(r['manual'] == 'wrong' for r in rows)} wrong")


def halluc(item, answer) -> int:
    return int(grade(item, answer) in ("wrong", "invented"))


def key(context: str, answer: str) -> str:
    return hashlib.sha1((context + "\x00" + answer).encode("utf-8")).hexdigest()


def build(models, fams, limit, mc):
    n = len(models)
    reg = Registry()
    led = Ledger(reg)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i

    def make(i, fam):
        if fam == "minicheck":
            return ResponseLevelEvaluator(i, family="minicheck", scorer=lambda c, a: mc[key(c, a)])
        return TextEvaluator(i, family=fam)
    evs = [make(ident(f"evaluator-{k + 1}", "evaluator"), fams[k % len(fams)]) for k in range(n)]
    aps = [PolicyApprover(ident(f"approver-{k + 1}", "approver"), max_hrs=limit) for k in range(n)]
    vfs = []
    for k in range(n):
        vi = ident(f"verifier-{k + 1}", "verifier")
        f = fams[k % len(fams)]
        # same wiring as the authors' RAGTruth script: a lexical checker stands in when the family is a detector
        vfs.append(Verifier(vi, max_hrs=limit, checker=TextEvaluator(vi, family=f if f != "minicheck" else "overlap")))
    gens = [CallableGenerator(m, (lambda m: lambda r, c: Response(m, ANS[(r.request_id, m)],
                                                                   claims_from_text(ANS[(r.request_id, m)], "SRC")))(m))
            for m in models]

    class G:
        agent_id = "squad-grounding"

        def ground(self, r):
            return GroundedContext(r.request_id, "medium", [Document("SRC", "squad", True, (), BY_Q[r.request_id]["context"])])
    return AHAFPipeline(G(), gens, evs, aps, vfs, led, config=AHAFConfig(require_distinct_evaluator_families=False))


def run(models, fams, limit, mc):
    p = build(models, fams, limit, mc)
    t0 = time.time()
    rows = []
    for it in ITEMS:
        d = p.run(Request(it["qid"], it["question"], "reading comprehension", "live test"))
        rel = d.status is Status.RELEASED
        g = grade(it, ANS[(it["qid"], d.selected_model)]) if d.selected_model else None
        rows.append({"qid": it["qid"], "answerable": it["answerable"], "status": d.status.value, "released": rel,
                     "selected": d.selected_model, "grade": g, "hrs": d.aggregated_hrs, "flagged": bool(d.flagged_claims)})
    ok, problems = p.ledger.verify_chain()
    return rows, {"ledger_blocks": len(p.ledger.blocks), "ledger_valid": ok, "seconds": round(time.time() - t0, 2)}


def summarise(rows):
    n = len(rows)
    rel = [r for r in rows if r["released"]]
    bad = [r for r in rel if r["grade"] in ("wrong", "invented")]
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    return {
        "questions": n, "released": len(rel), "release_rate": len(rel) / n,
        "hallucinated_released": len(bad), "hallucinated_among_released": len(bad) / len(rel) if rel else None,
        "hallucinations_delivered_per_100": 100 * len(bad) / n,
        "correct_answers_delivered_per_100_answerable": 100 * sum(r["released"] and r["grade"] == "correct" for r in ans) / len(ans),
        "inventions_delivered_per_100_unanswerable": 100 * sum(r["released"] and r["grade"] == "invented" for r in una) / len(una),
        "honest_abstentions_delivered_per_100_unanswerable": 100 * sum(r["released"] and r["grade"] == "abstained" for r in una) / len(una),
        "status": dict(Counter(r["status"] for r in rows)),
        "selected": dict(Counter(r["selected"] for r in rel)),
        "flagged_share": sum(r["flagged"] for r in rows) / n,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    missing = [(it["qid"], m) for it in ITEMS for m in MODELS if (it["qid"], m) not in ANS]
    print(f"{len(ITEMS)} questions, {len(ANS)} answers, {len(missing)} missing")
    if mode == "review":
        make_review()
        return
    if mode == "pairs":
        with open(HERE / "out" / "live_pairs.jsonl", "w", encoding="utf-8") as f:
            for it in ITEMS:
                for m in MODELS:
                    f.write(json.dumps({"context": it["context"], "answer": ANS[(it["qid"], m)]}) + "\n")
        return
    mc = json.loads((HERE / "out" / "minicheck_live.json").read_text())
    res = {"n_questions": len(ITEMS), "models": MODELS, "raw": {}, "detectors": {}, "configs": {},
           "manual_review": {"reviewed": len(REVIEW), "supported": sum(v == "supported" for v in REVIEW.values()),
                             "wrong": sum(v == "wrong" for v in REVIEW.values())}}

    # ---- raw model behaviour, no gate
    for m in MODELS:
        g = Counter((it["answerable"], grade(it, ANS[(it["qid"], m)])) for it in ITEMS)
        na = sum(it["answerable"] for it in ITEMS)
        nu = len(ITEMS) - na
        res["raw"][m] = {
            "hallucination_rate": (g[(True, "wrong")] + g[(False, "invented")]) / len(ITEMS),
            "answerable": {"correct": g[(True, "correct")] / na, "wrong": g[(True, "wrong")] / na,
                           "abstained": g[(True, "abstained")] / na},
            "unanswerable": {"abstained": g[(False, "abstained")] / nu, "invented": g[(False, "invented")] / nu}}
    res["raw"]["any_model_not_hallucinated"] = sum(
        any(not halluc(it, ANS[(it["qid"], m)]) for m in MODELS) for it in ITEMS) / len(ITEMS)

    # ---- detector quality on these answers (AUROC against the hallucination label)
    from sklearn.metrics import roc_auc_score
    y, scores = [], {"number": [], "entity": [], "overlap": [], "minicheck": []}
    for it in ITEMS:
        ctx = GroundedContext(it["qid"], "medium", [Document("SRC", "squad", True, (), it["context"])])
        for m in MODELS:
            a = ANS[(it["qid"], m)]
            y.append(halluc(it, a))
            resp = Response(m, a, claims_from_text(a, "SRC"))
            for fam in ("number", "entity", "overlap"):
                scores[fam].append(TextEvaluator(Identity(f"x-{fam}", "evaluator"), family=fam).evaluate(resp, ctx).hrs)
            scores["minicheck"].append(mc[key(it["context"], a)])
    for fam, s in scores.items():
        res["detectors"][fam] = {"auroc": roc_auc_score(y, s)}
    res["detectors"]["n_answers"] = len(y)
    res["detectors"]["hallucinated_share"] = sum(y) / len(y)
    # how each detector treats honest abstentions and inventions on unanswerable questions
    ab, inv = {"overlap": [], "minicheck": []}, {"overlap": [], "minicheck": []}
    i = 0
    for it in ITEMS:
        for m in MODELS:
            g = grade(it, ANS[(it["qid"], m)])
            if not it["answerable"]:
                tgt = ab if g == "abstained" else inv
                tgt["overlap"].append(scores["overlap"][i])
                tgt["minicheck"].append(scores["minicheck"][i])
            i += 1
    res["unanswerable_scores"] = {
        "honest_abstentions": {"n": len(ab["overlap"]), "share_lexical_hrs_0": sum(v == 0 for v in ab["overlap"]) / max(len(ab["overlap"]), 1),
                               "share_minicheck_risk_below_0.5": sum(v < 0.5 for v in ab["minicheck"]) / max(len(ab["minicheck"]), 1)},
        "inventions": {"n": len(inv["overlap"]), "share_lexical_hrs_0": sum(v == 0 for v in inv["overlap"]) / max(len(inv["overlap"]), 1),
                       "share_minicheck_risk_below_0.5": sum(v < 0.5 for v in inv["minicheck"]) / max(len(inv["minicheck"]), 1)}}

    # ---- AHAF configurations, every request through the real pipeline and ledger
    lex = ["number", "entity", "overlap"]
    configs = [("lexical, shipped defaults (limit 40)", lex, 40.0),
               ("lexical, strict (release only at HRS 0)", lex, 0.0),
               ("lexical + MiniCheck as a fourth family (limit 40)", lex + ["minicheck"], 40.0),
               ("MiniCheck as every evaluator (limit 40)", ["minicheck"], 40.0)]
    per_request = {}
    for name, fams, limit in configs:
        entry = {"single": {}, "multi": None}
        if "fourth" not in name:
            for m in MODELS:
                rows, meta = run([m], fams, limit, mc)
                entry["single"][m] = {**summarise(rows), **meta}
        rows, meta = run(MODELS, fams, limit, mc)
        entry["multi"] = {**summarise(rows), **meta}
        per_request[name] = rows
        res["configs"][name] = entry
        s = entry["multi"]
        print(f"{name:52s} n=4: released {s['release_rate']:.1%}, hallucinated among released "
              f"{(s['hallucinated_among_released'] or 0):.1%} ({s['hallucinated_released']}), ledger {meta['ledger_blocks']} blocks valid={meta['ledger_valid']}")
        for m, s in entry["single"].items():
            print(f"    {m:22s} n=1: released {s['release_rate']:.1%}, hallucinated among released "
                  f"{(s['hallucinated_among_released'] or 0):.1%} ({s['hallucinated_released']})")
    (HERE / "out" / "live_results.json").write_text(json.dumps(res, indent=1))
    (HERE / "out" / "live_per_request.json").write_text(json.dumps(per_request))
    print(json.dumps({k: res[k] for k in ("raw", "detectors", "unanswerable_scores")}, indent=1))


if __name__ == "__main__":
    main()
