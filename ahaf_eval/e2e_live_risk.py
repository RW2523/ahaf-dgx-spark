"""Live end-to-end check of the risk-based refusal rule (ahaf.abstention.RISK_BASED_RULE).

The first N requests of the RGB question set each go through the patched package twice in one process: once
declared high risk and once declared medium risk. The four local models are called inside stage 4 (once per
request and model, so both runs see the same answers), the package's own stage 2 sets the risk class, MiniCheck
scores on the GPU, and the ledger is written, verified and exported.

Checked for every decision:
  * the ledger records the risk class, the rule entry that applied and the number of refusals it asks for;
  * the refusal is released exactly when that number is met (1 for high risk, 2 otherwise);
  * when the cached run exists, the decision equals the one fix_eval.py reached with the plain rule the risk class
    selects ("one" for high risk, 2 for the rest).

    venv/bin/python e2e_live_risk.py [n_requests=20]   -> out/e2e_v2/live_risk.json, out/e2e_v2/live_risk_ledger.json
"""
import json
import sys
import time
from collections import Counter

import e2e_live as e2e
from e2e_live import HERE, MODELS, OUT, Request, Status, live_gen

from ahaf import RISK_BASED_RULE


def main():
    import fix_eval
    n_requests = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads((HERE / "out" / "live_items_rgb.json").read_text())[:n_requests]
    by_q = {it["qid"]: it for it in items}
    live_gen.NUM_CTX = 4096
    score, calls = e2e.make_scorer()
    answers = {}

    def model_fn(m):
        def fn(r):
            qid = r.request_id.split("|")[0]
            if (qid, m) not in answers:                      # one live call per request and model
                answers[(qid, m)] = live_gen.ask(m, by_q[qid]["context"], by_q[qid]["question"])[0]
            return answers[(qid, m)]
        return fn

    contexts = {f"{q}|{c}": it["context"] for q, it in by_q.items() for c in ("high", "medium")}
    p = e2e.build(score, {m: model_fn(m) for m in MODELS}, contexts, rule=RISK_BASED_RULE, stage2=True)
    rows, t0 = [], time.time()
    try:
        for it in items:
            for declared in ("high", "medium"):
                rid = f"{it['qid']}|{declared}"
                d = p.run(Request(rid, it["question"], "reading comprehension", "live risk-rule test",
                                  declared_risk=declared))
                rec = p.ledger.records(rid, "AGGREGATE")[0].payload
                need = rec["required_abstentions"]
                refused = len(d.abstentions)
                rows.append({"qid": it["qid"], "declared": declared, "answerable": it["answerable"],
                             "risk_class": rec["risk_class"], "rule_entry": rec["abstention_rule"],
                             "required_refusals": need, "refused": refused, "status": d.status.value,
                             "selected": d.selected_model, "released_text": d.released_text,
                             "rule_followed": (d.status is Status.RELEASED_ABSTENTION) == (refused >= need),
                             "ledger_fields_ok": rec["risk_class"] == declared
                                                 and need == (1 if declared == "high" else 2)})
                print(f"  {rid:16s} class {rec['risk_class']:6s} needs {need}  {e2e.describe(d)}", flush=True)
    finally:
        e2e.unload()
    ok, problems = p.ledger.verify_chain()
    (OUT / "live_risk_ledger.json").write_text(json.dumps(p.ledger.export(), default=str))

    pairs = {}
    for r in rows:
        pairs.setdefault(r["qid"], {})[r["declared"]] = r
    differ = [q for q, v in pairs.items() if v["high"]["status"] != v["medium"]["status"]]
    summary = {"requests": len(items), "decisions": len(rows), "model_calls": len(answers),
               "status_by_declared_risk": {c: dict(Counter(r["status"] for r in rows if r["declared"] == c))
                                           for c in ("high", "medium")},
               "rule_followed": f"{sum(r['rule_followed'] for r in rows)} of {len(rows)}",
               "ledger_fields_ok": f"{sum(r['ledger_fields_ok'] for r in rows)} of {len(rows)}",
               "requests_where_risk_class_changed_the_outcome": differ,
               "ledger_blocks": len(p.ledger.blocks), "ledger_valid": ok, "ledger_problems": problems[:5],
               "wall_seconds": round(time.time() - t0, 1),
               "minicheck_calls_asked": calls["asked"], "minicheck_calls_scored": calls["scored"]}

    pr = HERE / "out" / "fix_per_request.json"
    if pr.exists():
        per = json.loads(pr.read_text()).get("rgb", {})
        if fix_eval.FIX in per and fix_eval.RULE_2 in per:
            cached = {"high": {r["qid"]: r for r in per[fix_eval.FIX]},
                      "medium": {r["qid"]: r for r in per[fix_eval.RULE_2]}}
            same = [(r["status"], r["selected"]) == (cached[r["declared"]][r["qid"]]["status"],
                                                     cached[r["declared"]][r["qid"]]["selected"]) for r in rows]
            stored = fix_eval.QSet("rgb").ans
            summary["same_decision_as_cached_run"] = f"{sum(same)} of {len(rows)}"
            summary["differing_decisions"] = [f"{r['qid']}|{r['declared']}" for r, s in zip(rows, same) if not s]
            summary["same_answer_text_as_stored"] = (f"{sum(stored.get(k) == v for k, v in answers.items())} "
                                                     f"of {len(answers)}")
    print(json.dumps(summary, indent=1))
    (OUT / "live_risk.json").write_text(json.dumps({"summary": summary, "decisions": rows,
                                                    "answers": {f"{q}|{m}": a for (q, m), a in answers.items()}}, indent=1))


if __name__ == "__main__":
    main()
