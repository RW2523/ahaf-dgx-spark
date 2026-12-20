"""Final verdicts for answers to answerable questions of a RepLiQA-style set: the strict rule, the 32B grader, and a hand
check of every answer the grader gave P < 0.9 (as repliqa_review.py did for the first sample).

    python3 review_set.py list <set> [extra answers .jsonl ...]     print the answers to hand check, sorted by P
    python3 review_set.py write <set> <wrong: i,j,...> <partial: i,j,...> [extra ...]   -> out/live_manual_review_<set>.json

The hand check is done before any gate is run on the set: it sees the question, the reference answer, the evidence and
the answer, never which system released it.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from signals import GEN, OUT, TAGS, akey, answers, items


def table(name, extra):
    g = json.loads((OUT / f"{name}_grades.json").read_text())
    ans, more, R = answers(name), {}, {}
    for f in extra:
        for line in Path(f).read_text().splitlines():
            d = json.loads(line)
            more.setdefault(d["qid"], set()).add(d["answer"])
    for it in items(name):
        if it["answerable"]:
            for a in {ans[(it["qid"], m)] for m in GEN} | more.get(it["qid"], set()):
                k = akey(it["qid"], a)
                if k in g:
                    R[k] = {"qid": it["qid"], "question": it["question"], "gold": it["gold"][0], "evidence": it["evidence"], "answer": a, "grader": g[k]}
    return R, sorted((k for k in R if R[k]["grader"] < .9), key=lambda k: (R[k]["grader"], k))


def list_(name, *extra):
    R, low = table(name, extra)
    print(len(R), "graded answers;", len(low), "to hand check")
    for i, k in enumerate(low):
        r = R[k]
        print(f"\n[{i}] P={r['grader']:.3f}\n Q: {r['question']}\n GOLD: {r['gold']}\n EVIDENCE: {r['evidence'][:600]}\n ANSWER: {r['answer'][:700]}")


def write(name, wrong, partial, *extra):
    R, low = table(name, extra)
    W = {int(x) for x in wrong.split(",") if x.strip() != ""}
    P = {int(x) for x in partial.split(",") if x.strip() != ""}
    assert W | P <= set(range(len(low))) and not W & P
    for i, k in enumerate(low):
        R[k].update(manual="wrong" if i in W else "supported", partial=i in P, by="hand")
    for r in R.values():
        r.setdefault("manual", "supported")
        r.setdefault("by", "rule" if r["grader"] == 2 else "grader")
        r.pop("evidence", None)
    (OUT / f"live_manual_review{TAGS[name]}.json").write_text(json.dumps(list(R.values()), indent=1))
    print(Counter((r["by"], r["manual"]) for r in R.values()), "partial:", sum(r.get("partial", False) for r in R.values()))


if __name__ == "__main__":
    {"list": list_, "write": write}[sys.argv[1]](*sys.argv[2:])
