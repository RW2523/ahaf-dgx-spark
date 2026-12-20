"""Qwen 4 as the answer writer: one generator at a time on the development set repliqa (600 requests, 300 unanswerable),
without a gate and with the frozen v4-fast rule (Nemotron 3.5 Decision, release when 100 * max(answer risk, request
risk) <= 1). Grading is automatic, as in rag_e2e.py: word-and-number rule, else the 32B grader at P >= 0.5.

    venv/bin/python qwen4_writer.py            -> out/next/qwen4_writer.json

Needs: out/next/answers_qwen4_repliqa.jsonl (gen_model.py), its answers scored by nem_judge.py --extra and graded by
grade_set.py repliqa <file>. If out/sig_judge_qwen4_repliqa.json holds Qwen 4's judgments of its own answers
(big_judge.py --extra), the row "Qwen 4 checks itself" is added, with the limit chosen for Qwen 4 in qwen4_eval.py.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import AbstentionDetector                                   # noqa: E402
from ahaf.agreement import informative                                # noqa: E402
from signals import GEN, OUT, akey, answers, items                    # noqa: E402

NAME, NEM_LIMIT, QWEN4_LIMIT = "repliqa", 1.0, 10.0
DET = AbstentionDetector()


def load(p):
    return {d["qid"]: d["answer"] for d in map(json.loads, Path(p).read_text().splitlines())}


def main():
    its = items(NAME)
    g = json.loads((OUT / f"{NAME}_grades.json").read_text())
    nem = json.loads((OUT / f"sig_judge_nemotron_{NAME}.json").read_text())
    q4p = OUT / f"sig_judge_qwen4_{NAME}.json"
    q4 = json.loads(q4p.read_text()) if q4p.exists() else {}
    writers = {m: {q: a for (q, mm), a in answers(NAME).items() if mm == m} for m in GEN}
    if (OUT / "big_answers_repliqa.jsonl").exists():
        writers["qwen2.5vl:32b"] = load(OUT / "big_answers_repliqa.jsonl")
    writers["qwen4:35b-a3b"] = load(OUT / "next" / f"answers_qwen4_{NAME}.jsonl")

    def correct(it, a):
        v = g.get(akey(it["qid"], a))
        if v is None:
            wg, ng = informative(it["gold"][0], it["question"])
            wa, na = informative(a, it["question"])
            return bool((wg or ng) and ng <= na and (len(wg & wa) / len(wg) if wg else 1) >= 0.75)
        return v >= 0.5

    def per_request(A, J, limit):
        """(hallucinated, correct) per request; None when a needed judgment is missing."""
        out = []
        for it in its:
            a = A[it["qid"]]
            if DET.is_abstention(a):
                out.append((0, 0, "refusal"))
                continue
            bad = (not correct(it, a)) if it["answerable"] else True
            if J is not None:
                k = akey(it["qid"], a)
                if k not in J or it["qid"] not in J:
                    return None
                if 100 * max(1 - J[k], 1 - J[it["qid"]]) > limit:
                    out.append((0, 0, "nothing"))
                    continue
            out.append((int(bad), int(not bad), "answer"))
        return out

    def summary(rows):
        n, na = len(its), sum(i["answerable"] for i in its)
        h, c = sum(r[0] for r in rows), sum(r[1] for r in rows)
        return {"hallucinated": h, "correct": c, "refusals_unanswerable": sum(r[2] == "refusal" and not it["answerable"] for r, it in zip(rows, its)),
                "refusals_answerable": sum(r[2] == "refusal" and it["answerable"] for r, it in zip(rows, its)),
                "hallucinated_per_100": round(100 * h / n, 1), "correct_per_100_answerable": round(100 * c / na, 1),
                "hallucinated_share_of_released": round(100 * h / max(1, h + c), 1)}

    res, P = {}, {}
    print(f"{'answer writer':22s} {'gate':28s} halluc/100  correct/100 answerable  halluc among released   refused: unanswerable, answerable")
    for w, A in writers.items():
        for gate, J, lim in (("none", None, None), ("Nemotron, limit 1", nem, NEM_LIMIT), ("Qwen 4, limit 10", q4, QWEN4_LIMIT)):
            rows = per_request(A, J, lim)
            if rows is None:
                continue
            s = summary(rows)
            res[f"{w} | {gate}"], P[w, gate] = s, rows
            print(f"{w:22s} {gate:28s} {s['hallucinated_per_100']:6.1f}  {s['correct_per_100_answerable']:12.1f}  {s['hallucinated_share_of_released']:18.1f}%"
                  f"        {s['refusals_unanswerable']:4d}, {s['refusals_answerable']:3d}     ({s['hallucinated']} hallucinated, {s['correct']} correct)")

    def boot(a, b, label):
        rng, n = random.Random(0), len(a)
        dh, dc = [], []
        for _ in range(5000):
            ix = [rng.randrange(n) for _ in range(n)]
            dh.append(100 * sum(a[i][0] - b[i][0] for i in ix) / n)
            dc.append(100 * sum(a[i][1] - b[i][1] for i in ix) / n)
        dh.sort(), dc.sort()
        d = {"hallucinated": [round(100 * sum(x[0] - y[0] for x, y in zip(a, b)) / n, 1), round(dh[125], 1), round(dh[4875], 1)],
             "correct": [round(100 * sum(x[1] - y[1] for x, y in zip(a, b)) / n, 1), round(dc[125], 1), round(dc[4875], 1)]}
        res.setdefault("paired", {})[label] = d
        print(f"{label}: hallucinated per 100 requests {d['hallucinated'][0]} [{d['hallucinated'][1]}, {d['hallucinated'][2]}], correct per 100 requests {d['correct'][0]} [{d['correct'][1]}, {d['correct'][2]}]")

    print("\npaired differences (95% interval, 5,000 bootstrap samples)")
    q, b = "qwen4:35b-a3b", "qwen2.5:7b-instruct"
    boot(P[q, "none"], P[b, "none"], "Qwen 4 minus qwen2.5 7B, no gate")
    if (q, "Nemotron, limit 1") in P:
        boot(P[q, "Nemotron, limit 1"], P[b, "Nemotron, limit 1"], "Qwen 4 minus qwen2.5 7B, Nemotron gate")
    (OUT / "next" / "qwen4_writer.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
