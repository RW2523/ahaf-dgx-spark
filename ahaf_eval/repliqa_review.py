"""Final verdicts for answers to answerable RepLiQA questions: strict rule, 32B grader, and a hand check of the 45 answers the
grader gave P < 0.9. Hand verdicts are by position in the list sorted by P.   -> out/live_manual_review_repliqa.json"""
import json
from signals import *
WRONG = {0, 2, 3, 4, 6, 21}          # wrong recipe; misread the question; zero trust credited to the wrong source (2); roles of the bureau invented (2)
PARTIAL = {5, 8, 9, 11, 12, 13, 19, 23, 26, 30, 31, 39, 44}      # true in the document, does not give all of what was asked
g = json.loads((OUT / "repliqa_grades.json").read_text()); ans = answers("repliqa")
big = {json.loads(l)["qid"]: json.loads(l)["answer"] for l in (OUT / "big_answers_repliqa.jsonl").read_text().splitlines()}
R = {}
for it in items("repliqa"):
    if it["answerable"]:
        for a in {ans[(it["qid"], m)] for m in GEN} | {big[it["qid"]]}:
            k = akey(it["qid"], a)
            if k in g: R[k] = {"qid": it["qid"], "question": it["question"], "gold": it["gold"][0], "answer": a, "grader": g[k]}
low = sorted((k for k in R if R[k]["grader"] < .9), key=lambda k: R[k]["grader"]); assert len(low) == 45
for i, k in enumerate(low): R[k].update(manual="wrong" if i in WRONG else "supported", partial=i in PARTIAL, by="hand")
for k, r in R.items(): r.setdefault("manual", "supported"); r.setdefault("by", "rule" if r["grader"] == 2 else "grader")
(OUT / "live_manual_review_repliqa.json").write_text(json.dumps(list(R.values()), indent=1))
from collections import Counter; print(Counter((r["by"], r["manual"]) for r in R.values()), sum(r.get("partial", False) for r in R.values()))
