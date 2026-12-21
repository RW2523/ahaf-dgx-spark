"""Post-hoc: recount the finance set for v3, v4 and v4-fast after the hand check of the 'unanswerable' labels.

A released answer on a question in `answer_stated_in_remaining_context` is counted as supported, not hallucinated.
Only the 28 questions on which v3, v4 or v4-fast released a labelled-hallucinated answer were read, so the other rows
(the original gate, the single models) cannot be recounted and keep the label-based figures.
Run: python3 domain_audit.py
"""
import json
from pathlib import Path
DOM = Path(__file__).parent / "out" / "domain"
aud = json.loads((DOM / "finance_label_audit.json").read_text())
ok = set(aud["answer_stated_in_remaining_context"])
rows = json.loads((DOM / "test_rows_finance.json").read_text())
out = {}
for k in ("AHAF v3 (frozen 2026-12-14)", "AHAF v4 (v3 + Nemotron verifier)", "AHAF v4-fast (Nemotron only)"):
    r = rows[k]
    lab = sum(x["outcome"] == "hallucinated" for x in r)
    h = sum(x["outcome"] == "hallucinated" and x["qid"] not in ok for x in r)
    rel = sum(x["outcome"] in ("hallucinated", "correct") for x in r)
    out[k] = {"hallucinated_by_labels": lab, "hallucinated_after_check": h, "released_answers": rel,
              "per_100_requests_after_check": round(100 * h / len(r), 1), "share_of_released_after_check": round(100 * h / rel, 1)}
    print(f"{k:36s} by labels {lab:3d}  after check {h:3d}  = {100*h/len(r):.1f} per 100 requests, {100*h/rel:.1f}% of {rel} released answers")
(DOM / "finance_after_label_check.json").write_text(json.dumps(out, indent=1))
