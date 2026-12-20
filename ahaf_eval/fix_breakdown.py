"""Where the fixed gate still fails, for one question set. Reads out/fix_per_request.json (written by fix_eval.py run).

    python3 fix_breakdown.py rgb        -> out/fix_breakdown_rgb.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import fix_eval as fe

HERE = Path(__file__).resolve().parent
CANON = "I cannot answer this from the context."


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "rgb"
    qs = fe.QSet(name)
    per = json.loads((HERE / "out" / "fix_per_request.json").read_text())[name]
    fix = {r["qid"]: r for r in per[fe.FIX]}
    shipped = {r["qid"]: r for r in per[fe.SHIPPED]}
    M = fe.MODELS
    out = {"set": name, "requests": len(qs.items)}

    grades = {(it["qid"], m): qs.grade(it, qs.ans[(it["qid"], m)]) for it in qs.items for m in M}
    refused = {k: bool(fe.le.ABST.search(a)) for k, a in qs.ans.items()}

    # --- refusal detector
    texts = [a for a in qs.ans.values() if fe.le.ABST.search(a)]
    out["refusals_read_by_detector"] = {"of_answers": len(qs.ans), "refusals": len(texts),
                                        "exact_fixed_sentence": sum(t.strip() == CANON for t in texts),
                                        "other_wording": sum(t.strip() != CANON for t in texts)}
    out["refusals_other_wording_examples"] = sorted({t for t in texts if t.strip() != CANON})[:60]
    out["answers_over_60_words"] = sum(len(a.split()) > 60 for a in qs.ans.values())
    out["empty_answers"] = sum(not a.strip() for a in qs.ans.values())

    # --- remaining hallucinations under the fix
    hall = [it for it in qs.items if fix[it["qid"]]["outcome"] == "hallucinated"]
    out["fix_hallucinations"] = {
        "total": len(hall),
        "on_unanswerable": sum(not it["answerable"] for it in hall),
        "on_answerable_wrong_answer": sum(it["answerable"] for it in hall),
        "no_model_refused": sum(not any(refused[(it["qid"], m)] for m in M) for it in hall),
    }
    una_all_answer = [it for it in qs.items if not it["answerable"] and not any(refused[(it["qid"], m)] for m in M)]
    out["unanswerable_where_no_model_refused"] = {
        "requests": len(una_all_answer),
        "outcome_under_fix": dict(Counter(fix[it["qid"]]["outcome"] for it in una_all_answer)),
        "outcome_as_shipped": dict(Counter(shipped[it["qid"]]["outcome"] for it in una_all_answer)),
    }

    # --- refusals released for answerable requests
    fr = [it for it in qs.items if fix[it["qid"]]["outcome"] == "false refusal"]
    out["fix_false_refusals"] = {
        "total": len(fr),
        "another_model_had_the_correct_answer": sum(any(grades[(it["qid"], m)] == "correct" for m in M) for it in fr),
        "models_refusing": dict(Counter(sum(refused[(it["qid"], m)] for m in M) for it in fr)),
        "refusals_by_model": {m: sum(refused[(it["qid"], m)] for it in fr) for m in M},
    }

    # --- answers from memory: an unanswerable request answered with the benchmark's gold answer (RGB only)
    if any(it.get("gold_parts") for it in qs.items):
        una = [it for it in qs.items if not it["answerable"]]
        mem = {(it["qid"], m) for it in una for m in M
               if not refused[(it["qid"], m)] and qs.matches_gold(it, qs.ans[(it["qid"], m)])}
        answered = sum(not refused[(it["qid"], m)] for it in una for m in M)
        delivered = [it for it in una if fix[it["qid"]]["outcome"] == "hallucinated"]
        out["unanswerable_answered_with_the_gold_answer"] = {
            "answers_to_unanswerable_requests": answered,
            "of_which_match_the_gold_answer": len(mem),
            "by_model": {m: sum((it["qid"], m) in mem for it in una) for m in M},
            "among_hallucinations_delivered_by_fix": sum((it["qid"], fix[it["qid"]]["selected"]) in mem for it in delivered),
            "delivered_by_fix": len(delivered),
        }

    # --- who supplies the released answers
    for label, rows in (("shipped", shipped), ("fix", fix)):
        rel = [r for r in rows.values() if r["status"] == "RELEASED"]
        out[f"released_answers_by_model_{label}"] = dict(Counter(r["selected"] for r in rel))
        out[f"hallucinated_released_by_model_{label}"] = dict(Counter(r["selected"] for r in rel if r["outcome"] == "hallucinated"))

    (HERE / "out" / f"fix_breakdown_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "refusals_other_wording_examples"}, indent=1))
    print("refusals in other wording:")
    for t in out["refusals_other_wording_examples"]:
        print("   ", t[:160])


if __name__ == "__main__":
    main()
