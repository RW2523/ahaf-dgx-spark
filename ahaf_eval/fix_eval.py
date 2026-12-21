"""Re-test of the stage 5 fix (refusal outcome + question-aware check) built into ../ahaf_v2/ahaf_multiagent.

Three question sets, every request through the real pipeline and ledger of the patched package:

  design    the 240 questions the fix was designed on            (out/live_items.json)
  heldout   400 questions on passages that set never used       (out/live_items_heldout.json)
  rgb       598 requests from another benchmark (news, RGB)     (out/live_items_rgb.json, built by rgb_prep.py)

    python3 fix_eval.py pairs heldout     -> out/live_pairs_all_heldout.jsonl   (input for score_minicheck.py pairs)
    python3 fix_eval.py review heldout    -> out/live_review_candidates_heldout.json (answers to check by hand)
    python3 fix_eval.py run               -> out/fix_results.json, out/fix_per_request.json
"""
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHED = HERE.parent / "ahaf_v2" / "ahaf_multiagent"
sys.path.insert(0, str(PATCHED))

import ahaf  # noqa: E402
from ahaf import (RISK_BASED_RULE, AbstentionDetector, AHAFConfig, AHAFPipeline, CallableGenerator, Document, Identity, Ledger,  # noqa: E402
                  Registry, Request, Response, Status)
from ahaf.agents import PolicyApprover, Verifier  # noqa: E402
from ahaf.detectors import ResponseLevelEvaluator  # noqa: E402
from ahaf.grounding import ContextValidator  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402
from ahaf.text_eval import TextEvaluator, claims_from_text  # noqa: E402

assert str(PATCHED) in ahaf.__file__, "fix_eval must run against the patched package"

# grading helpers (refusal phrasing, answer normalisation, cache key) are shared with the first evaluation
_spec = importlib.util.spec_from_file_location("live_eval", HERE / "live_eval.py")
le = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(le)

MODELS = le.MODELS
LEX = ["number", "entity", "overlap"]
QA1 = "{question} {answer}"
QA2 = 'The answer to the question "{question}" is: {answer}'
TAGS = {"design": "", "heldout": "_heldout", "rgb": "_rgb", "repliqa": "_repliqa", "repliqa2": "_repliqa2",
        "legal": "_legal", "medical": "_medical", "finance": "_finance",     # domain sets (domain_prep.py), added 2026-12-20
        "finance2": "_finance2"}                                             # finance2_prep.py, added 2026-12-20


class QSet:
    def __init__(self, name):
        tag = TAGS[name]
        out = HERE / "out"
        self.name, self.tag = name, tag
        self.items = json.loads((out / f"live_items{tag}.json").read_text())
        self.by_q = {it["qid"]: it for it in self.items}
        self.ans = {}
        for line in (out / f"live_answers{tag}.jsonl").read_text().splitlines():
            d = json.loads(line)
            self.ans[(d["qid"], d["model"])] = d["answer"]
        rp = out / f"live_manual_review{tag}.json"
        self.review = {(d["qid"], d["answer"]): d["manual"] for d in json.loads(rp.read_text())} if rp.exists() else {}
        self.mc = {}
        for f in ([out / "minicheck_live.json", out / "minicheck_live_qa.json"] if name == "design"
                  else [out / f"minicheck_live_all{tag}.json"]):
            if f.exists():
                self.mc.update(json.loads(f.read_text()))

    def grade(self, item, answer):
        """correct / abstained / wrong (answerable question)   or   abstained / invented (unanswerable)."""
        abst = bool(le.ABST.search(answer))
        if not item["answerable"]:
            return "abstained" if abst else "invented"
        if self.matches_gold(item, answer):
            return "correct"
        if self.review.get((item["qid"], answer)) == "supported":
            return "correct"
        return "abstained" if abst else "wrong"

    @staticmethod
    def matches_gold(item, answer):
        """SQuAD: any gold answer is in the answer. RGB: every answer part is, by one of its aliases."""
        na = le.norm(answer)
        toks = set(na.split())

        def hit(g):
            ng = le.norm(g)
            return bool(ng) and (ng in na or set(ng.split()) <= toks)
        if item.get("gold_parts"):
            return all(any(hit(al) for al in part) for part in item["gold_parts"])
        return any(hit(g) for g in item["gold"])

    def statements(self, item, model):
        a, q = self.ans[(item["qid"], model)], item["question"].strip()
        return {"answer": a, "qa1": QA1.format(question=q, answer=a), "qa2": QA2.format(question=q, answer=a)}


# ----------------------------------------------------------------------------- pipeline construction
def high_half(qs, seed=5):
    """Half of the answerable and half of the unanswerable requests, fixed by the seed: the ones declared high risk."""
    rng, chosen = random.Random(seed), set()
    for flag in (True, False):
        ids = sorted(it["qid"] for it in qs.items if it["answerable"] is flag)
        chosen |= set(rng.sample(ids, len(ids) // 2))
    return chosen


def build(qs, models, evaluator, verifier, refusal_rule=None, keep_short=False, limit=40.0, risk="medium"):
    """evaluator: lexical | mc | qa      verifier: lexical | mc | qa2
    refusal_rule: None | one | majority | int | risk (the package's RISK_BASED_RULE: one refusal when the request
                  is classed high risk, two otherwise)
    risk: the stage 2 risk class of every request ("medium", "high"), or "half" (a fixed half is declared high
          risk), or "stage2" (the package's own ContextValidator decides, from the words of the question)"""
    n = len(models)
    reg = Registry()
    led = Ledger(reg)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i

    def lookup(c, s):
        return qs.mc[le.key(c, s)]

    def detector(i, kind):
        if kind == "mc":
            return ResponseLevelEvaluator(i, family="minicheck", scorer=lookup)
        return ResponseLevelEvaluator(i, family="minicheck-question-aware", scorer=lookup, question_aware=True,
                                      qa_template=QA2 if kind == "qa2" else QA1)

    evs, vfs = [], []
    for k in range(n):
        i = ident(f"evaluator-{k + 1}", "evaluator")
        evs.append(TextEvaluator(i, family=LEX[k % 3]) if evaluator == "lexical" else detector(i, evaluator))
    aps = [PolicyApprover(ident(f"approver-{k + 1}", "approver"), max_hrs=limit) for k in range(n)]
    for k in range(n):
        vi = ident(f"verifier-{k + 1}", "verifier")
        if verifier == "lexical":     # the authors' wiring: lexical checker, 'overlap' when stage 5 is a detector
            checker = TextEvaluator(vi, family=LEX[k % 3] if evaluator == "lexical" else "overlap")
        else:
            checker = detector(vi, verifier)
        vfs.append(Verifier(vi, max_hrs=limit, checker=checker))

    def gen(m):
        def fn(r, c):
            a = qs.ans[(r.request_id, m)]
            return Response(m, a, claims_from_text(a, "SRC", keep_short=keep_short))
        return CallableGenerator(m, fn)

    validator, declared_high = ContextValidator(), (high_half(qs) if risk == "half" else set())

    def risk_class(r):
        if risk == "stage2":
            return validator.classify_risk(r)
        if risk == "half":
            return "high" if r.request_id in declared_high else "medium"
        return risk

    class Grounding:
        agent_id = "squad-grounding"

        def ground(self, r):
            return GroundedContext(r.request_id, risk_class(r), [Document("SRC", "squad", True, (), qs.by_q[r.request_id]["context"])])

    cfg = AHAFConfig(require_distinct_evaluator_families=False)
    if refusal_rule is not None:
        cfg.abstention_detector = AbstentionDetector()
        cfg.abstention_rule = RISK_BASED_RULE if refusal_rule == "risk" else refusal_rule
    return AHAFPipeline(Grounding(), [gen(m) for m in models], evs, aps, vfs, led, config=cfg)


def outcome(qs, it, d):
    """What reached the user: correct | hallucinated | honest refusal | false refusal | nothing."""
    if d.status is Status.RELEASED_ABSTENTION:
        return "false refusal" if it["answerable"] else "honest refusal"
    if d.status is not Status.RELEASED:
        return "nothing"
    g = qs.grade(it, qs.ans[(it["qid"], d.selected_model)])
    if g == "correct":
        return "correct"
    if g in ("wrong", "invented"):
        return "hallucinated"
    return "false refusal" if it["answerable"] else "honest refusal"      # a model's own refusal was released


def run(qs, models, **kw):
    p = build(qs, models, **kw)
    t0 = time.time()
    rows = []
    for it in qs.items:
        d = p.run(Request(it["qid"], it["question"], "reading comprehension", "live test"))
        rows.append({"qid": it["qid"], "answerable": it["answerable"], "status": d.status.value,
                     "selected": d.selected_model, "outcome": outcome(qs, it, d), "hrs": d.aggregated_hrs,
                     "abstentions": len(d.abstentions),
                     "risk_class": p.ledger.records(it["qid"], "CONTEXT")[0].payload["risk_class"]})
    ok, _ = p.ledger.verify_chain()
    return rows, {"ledger_blocks": len(p.ledger.blocks), "ledger_valid": ok, "seconds": round(time.time() - t0, 2)}


def summarise(rows):
    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    c = Counter(r["outcome"] for r in rows)
    return {
        "questions": n,
        "hallucinations_delivered": c["hallucinated"],
        "hallucinations_delivered_per_100": round(100 * c["hallucinated"] / n + 1e-9, 1),
        "correct_delivered_per_100_answerable": round(100 * sum(r["outcome"] == "correct" for r in ans) / len(ans) + 1e-9, 1),
        "honest_refusals_per_100_unanswerable": round(100 * sum(r["outcome"] == "honest refusal" for r in una) / len(una) + 1e-9, 1),
        "inventions_delivered_per_100_unanswerable": round(100 * sum(r["outcome"] == "hallucinated" for r in una) / len(una) + 1e-9, 1),
        "false_refusals_per_100_answerable": round(100 * sum(r["outcome"] == "false refusal" for r in ans) / len(ans) + 1e-9, 1),
        "nothing_delivered_per_100": round(100 * c["nothing"] / n + 1e-9, 1),
        "outcomes": dict(c), "status": dict(Counter(r["status"] for r in rows)),
        "selected": dict(Counter(r["selected"] for r in rows if r["status"] == "RELEASED")),
    }


def raw_outcome(qs, it, m):
    g = qs.grade(it, qs.ans[(it["qid"], m)])
    if g == "correct":
        return "correct"
    if g in ("wrong", "invented"):
        return "hallucinated"
    return "false refusal" if it["answerable"] else "honest refusal"


def paired_bootstrap(a, b, reps=5000, seed=0):
    """95% interval for the difference (b - a) in hallucinations delivered per 100 questions, resampling questions."""
    rng = random.Random(seed)
    n = len(a)
    da = [int(r["outcome"] == "hallucinated") for r in a]
    db = [int(r["outcome"] == "hallucinated") for r in b]
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(100 * (sum(db[i] for i in idx) - sum(da[i] for i in idx)) / n)
    diffs.sort()
    return {"difference_per_100": round(100 * (sum(db) - sum(da)) / n, 1),
            "ci95": [round(diffs[int(0.025 * reps)], 1), round(diffs[int(0.975 * reps)], 1)]}


CONFIGS = [
    # name, build arguments
    ("shipped: lexical evaluators", dict(evaluator="lexical", verifier="lexical")),
    ("shipped wiring: MiniCheck on the answer alone", dict(evaluator="mc", verifier="lexical")),
    ("refusal outcome only, lexical evaluators", dict(evaluator="lexical", verifier="lexical", refusal_rule="one")),
    ("question-aware check only, no refusal outcome", dict(evaluator="qa", verifier="qa2", keep_short=True)),
    ("refusal outcome + MiniCheck on the answer alone", dict(evaluator="mc", verifier="mc", refusal_rule="one", keep_short=True)),
    ("FIX: refusal outcome + question-aware check", dict(evaluator="qa", verifier="qa2", refusal_rule="one", keep_short=True)),
    ("FIX with refusal rule 2 of 4", dict(evaluator="qa", verifier="qa2", refusal_rule=2, keep_short=True)),
    ("FIX with refusal rule majority (3 of 4)", dict(evaluator="qa", verifier="qa2", refusal_rule="majority", keep_short=True)),
    ("FIX with risk-based rule, every request classed high risk", dict(evaluator="qa", verifier="qa2", refusal_rule="risk", keep_short=True, risk="high")),
    ("FIX with risk-based rule, no request classed high risk", dict(evaluator="qa", verifier="qa2", refusal_rule="risk", keep_short=True, risk="medium")),
    ("FIX with risk-based rule, half the requests declared high risk", dict(evaluator="qa", verifier="qa2", refusal_rule="risk", keep_short=True, risk="half")),
    ("FIX with risk-based rule, risk class from the package's stage 2", dict(evaluator="qa", verifier="qa2", refusal_rule="risk", keep_short=True, risk="stage2")),
]
SHIPPED, FIX = CONFIGS[0][0], CONFIGS[5][0]
RULE_2, RISK_ALL_HIGH, RISK_NONE_HIGH, RISK_HALF, RISK_STAGE2 = (CONFIGS[k][0] for k in (6, 8, 9, 10, 11))


def evaluate_set(name):
    from sklearn.metrics import roc_auc_score
    qs = QSet(name)
    missing = [(it["qid"], m) for it in qs.items for m in MODELS if (it["qid"], m) not in qs.ans]
    assert not missing, f"{name}: {len(missing)} answers missing"
    res = {"questions": len(qs.items), "answers": len(qs.items) * len(MODELS),
           "manual_review": dict(Counter(qs.review.values())), "raw": {}, "detector_auroc_non_refusal_answers": {},
           "configs": {}}
    per_request = {}

    for m in MODELS:
        rows = [{"answerable": it["answerable"], "outcome": raw_outcome(qs, it, m), "status": "RAW", "selected": m}
                for it in qs.items]
        res["raw"][m] = summarise(rows)
        per_request[f"no gate: {m}"] = rows

    # detector quality on answers that are not refusals
    y, sc = [], {"lexical": [], "minicheck answer alone": [], "question-aware (evaluator form)": [],
                 "question-aware (verifier form)": []}
    ev = TextEvaluator(Identity("x", "evaluator"), family="overlap")
    for it in qs.items:
        ctx = GroundedContext(it["qid"], "medium", [Document("SRC", "squad", True, (), it["context"])])
        for m in MODELS:
            st = qs.statements(it, m)
            if le.ABST.search(st["answer"]):
                continue
            y.append(int(qs.grade(it, st["answer"]) in ("wrong", "invented")))
            sc["lexical"].append(ev.evaluate(Response(m, st["answer"], claims_from_text(st["answer"], "SRC")), ctx).hrs)
            sc["minicheck answer alone"].append(qs.mc[le.key(it["context"], st["answer"])])
            sc["question-aware (evaluator form)"].append(qs.mc[le.key(it["context"], st["qa1"])])
            sc["question-aware (verifier form)"].append(qs.mc[le.key(it["context"], st["qa2"])])
    res["detector_auroc_non_refusal_answers"] = {"n": len(y), "hallucinated_share": round(sum(y) / len(y), 3),
                                                 **{k: round(roc_auc_score(y, v), 3) for k, v in sc.items()}}

    for cname, kw in CONFIGS:
        rows, meta = run(qs, MODELS, **kw)
        entry = {"multi": {**summarise(rows), **meta}, "single": {}}
        per_request[cname] = rows
        if "rule" not in cname:
            for m in MODELS:
                r1, _ = run(qs, [m], **kw)
                entry["single"][m] = summarise(r1)
        if "risk-based" in cname:
            entry["by_risk_class"] = {c: summarise([r for r in rows if r["risk_class"] == c])
                                      for c in sorted({r["risk_class"] for r in rows})}
        res["configs"][cname] = entry
        s = entry["multi"]
        print(f"  {cname:50s} halluc {s['hallucinations_delivered_per_100']:5.1f}  correct/100 answerable "
              f"{s['correct_delivered_per_100_answerable']:5.1f}  honest refusal/100 unanswerable "
              f"{s['honest_refusals_per_100_unanswerable']:5.1f}  false refusal {s['false_refusals_per_100_answerable']:4.1f}  "
              f"nothing {s['nothing_delivered_per_100']:5.1f}  ledger ok={meta['ledger_valid']}")

    best_raw = min(MODELS, key=lambda m: res["raw"][m]["hallucinations_delivered"])
    res["fix_vs_shipped"] = paired_bootstrap(per_request[SHIPPED], per_request[FIX])
    res["fix_vs_best_ungated_model"] = {"model": best_raw,
                                        **paired_bootstrap(per_request[f"no gate: {best_raw}"], per_request[FIX])}
    print(f"  FIX minus shipped: {res['fix_vs_shipped']}   FIX minus best ungated model ({best_raw}): "
          f"{res['fix_vs_best_ungated_model']}")

    # The risk-based rule must reach, request by request, the decision of the plain rule its risk class selects.
    def same(a, b):
        return all((x["status"], x["selected"], x["outcome"]) == (y["status"], y["selected"], y["outcome"])
                   for x, y in zip(per_request[a], per_request[b]))

    one, two = ({r["qid"]: r for r in per_request[c]} for c in (FIX, RULE_2))
    mixed_ok = {c: all((r["status"], r["selected"], r["outcome"]) ==
                       tuple((one if r["risk_class"] == "high" else two)[r["qid"]][k] for k in ("status", "selected", "outcome"))
                       for r in per_request[c]) for c in (RISK_HALF, RISK_STAGE2)}
    res["risk_based_rule"] = {
        "all_high_equals_rule_one": same(RISK_ALL_HIGH, FIX),
        "none_high_equals_rule_two": same(RISK_NONE_HIGH, RULE_2),
        "half_declared_high_matches_per_request": mixed_ok[RISK_HALF],
        "stage2_matches_per_request": mixed_ok[RISK_STAGE2],
        "classed_high_by_stage2": sum(r["risk_class"] == "high" for r in per_request[RISK_STAGE2]),
        "half_vs_shipped": paired_bootstrap(per_request[SHIPPED], per_request[RISK_HALF]),
        "half_vs_best_ungated_model": paired_bootstrap(per_request[f"no gate: {best_raw}"], per_request[RISK_HALF]),
    }
    print(f"  risk-based rule: {res['risk_based_rule']}")
    return res, per_request


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "pairs":
        qs = QSet(sys.argv[2])
        seen, path = set(), HERE / "out" / f"live_pairs_all{qs.tag}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for it in qs.items:
                for m in MODELS:
                    for s in qs.statements(it, m).values():
                        if (it["context"], s) not in seen:
                            seen.add((it["context"], s))
                            f.write(json.dumps({"context": it["context"], "answer": s}) + "\n")
        print(f"{len(seen)} pairs -> {path}")
        return
    if mode == "review":
        qs = QSet(sys.argv[2])
        qs.review = {}
        rows, seen = [], set()
        for it in qs.items:
            for m in MODELS:
                a = qs.ans[(it["qid"], m)]
                if it["answerable"] and qs.grade(it, a) == "wrong" and (it["qid"], a) not in seen:
                    seen.add((it["qid"], a))
                    rows.append({"qid": it["qid"], "question": it["question"], "gold": it["gold"], "answer": a,
                                 "context": it["context"], "auto": "wrong", "manual": None})
        path = HERE / "out" / f"live_review_candidates{qs.tag}.json"
        path.write_text(json.dumps(rows, indent=1))
        print(f"{len(rows)} unique answers graded wrong on answerable questions -> {path}")
        return

    results, per_request = {}, {}
    for name in ("design", "heldout", "rgb"):
        if not (HERE / "out" / f"live_items{TAGS[name]}.json").exists():
            continue
        print(f"== {name}")
        results[name], per_request[name] = evaluate_set(name)
    # the options are off in the first configuration: it must reproduce the first evaluation request by request
    old = json.loads((HERE / "out" / "live_per_request.json").read_text())["lexical, shipped defaults (limit 40)"]
    new = per_request["design"][SHIPPED]
    same = [(o["status"], o["selected"]) for o in old] == [(r["status"], r["selected"]) for r in new]
    results["design"]["shipped_configuration_identical_to_original_package"] = same
    print(f"patched package with options off reproduces the original 240 decisions: {same}")
    (HERE / "out" / "fix_results.json").write_text(json.dumps(results, indent=1))
    (HERE / "out" / "fix_per_request.json").write_text(json.dumps(per_request))


if __name__ == "__main__":
    main()
