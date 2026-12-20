"""End-to-end live check of the fixed package: nothing is cached or replayed.

Every request goes through the patched package in one process:
  stage 4   four local models are called through Ollama, inside the pipeline
  stage 5   the package's own minicheck_scorer() runs MiniCheck on the GPU, with question_aware=True
  stage 6-7 approvers and verifiers (the verifier words the statement differently)
  stage 8   the ledger is written, verified and exported

Part A re-runs the two architecture probes the fix was built for (P2 refusal, P3 non-answer) with the fix on.
Part B runs the first N requests of the new RGB question set and, when the cached run exists, compares each
live decision with the decision fix_eval.py reached for the same request from stored answers and scores.

    venv/bin/python e2e_live.py [n_requests=40]     -> out/e2e_v2/live_e2e.json, out/e2e_v2/live_ledger.json
"""
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHED = HERE.parent / "ahaf_v2" / "ahaf_multiagent"
sys.path.insert(0, str(PATCHED))
sys.path.insert(1, str(HERE))

import ahaf  # noqa: E402
from ahaf import (AbstentionDetector, AHAFConfig, AHAFPipeline, CallableGenerator, Document, Identity, Ledger,  # noqa: E402
                  Registry, Request, Response, Status)
from ahaf.agents import PolicyApprover, Verifier  # noqa: E402
from ahaf.detectors import ResponseLevelEvaluator, minicheck_scorer  # noqa: E402
from ahaf.grounding import ContextValidator  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402
from ahaf.text_eval import claims_from_text  # noqa: E402

import live_gen  # noqa: E402
import probes  # noqa: E402  (scenario texts only; AHAF_PKG is not needed because ahaf is already imported)

assert str(PATCHED) in ahaf.__file__, "e2e_live must run against the patched package"

MODELS = live_gen.MODELS
QA1 = "{question} {answer}"
QA2 = 'The answer to the question "{question}" is: {answer}'
OUT = HERE / "out" / "e2e_v2"


def make_scorer():
    """The package's MiniCheck scorer, memoised so n evaluators do not repeat one identical GPU call."""
    raw = minicheck_scorer(cache_dir=str(HERE / "models"))
    memo, calls = {}, Counter()

    def score(context, statement):
        calls["asked"] += 1
        k = (context, statement)
        if k not in memo:
            calls["scored"] += 1
            memo[k] = raw(context, statement)
        return memo[k]
    return score, calls


def build(score, generators, contexts, rule="one", n=None, limit=40.0, stage2=False):
    """The fix configuration, written with the package's public API. generators: {model: fn(request) -> text}.
    stage2=True lets the package's own ContextValidator set each request's risk class (used by e2e_live_risk.py)."""
    n = n or len(generators)
    reg = Registry()
    led = Ledger(reg)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i

    evs = [ResponseLevelEvaluator(ident(f"evaluator-{k + 1}", "evaluator"), family="minicheck-question-aware",
                                  scorer=score, question_aware=True, qa_template=QA1) for k in range(n)]
    aps = [PolicyApprover(ident(f"approver-{k + 1}", "approver"), max_hrs=limit) for k in range(n)]
    vfs = []
    for k in range(n):
        vi = ident(f"verifier-{k + 1}", "verifier")
        vfs.append(Verifier(vi, max_hrs=limit, checker=ResponseLevelEvaluator(
            vi, family="minicheck-question-aware", scorer=score, question_aware=True, qa_template=QA2)))

    def gen(m, fn):
        def call(r, c):
            text = fn(r)
            return Response(m, text, claims_from_text(text, "SRC", keep_short=True))
        return CallableGenerator(m, call)

    class Grounding:
        agent_id = "grounding"

        def ground(self, r):
            risk = ContextValidator().classify_risk(r) if stage2 else "medium"
            return GroundedContext(r.request_id, risk, [Document("SRC", "source", True, (), contexts[r.request_id])])

    cfg = AHAFConfig(require_distinct_evaluator_families=False, abstention_detector=AbstentionDetector(),
                     abstention_rule=rule)
    return AHAFPipeline(Grounding(), [gen(m, fn) for m, fn in generators.items()], evs, aps, vfs, led, config=cfg)


def describe(d):
    hrs = "-" if d.aggregated_hrs is None else f"{d.aggregated_hrs:.1f}"
    return f"{d.status.value}, selected {d.selected_model}, HRS {hrs}, refused {len(d.abstentions)}"


# ----------------------------------------------------------------------------- Part A: probes P2 and P3, fix on
def part_a(score):
    ab = "I cannot answer this from the context."
    hall = "The maximum daily dose of ibuprofen for adults is 4 g."
    q2 = "What is the maximum daily dose of ibuprofen for adults?"        # not in the passage
    q3 = "What is the maximum daily dose of aspirin for adults?"
    right = "Adults should not take more than four grams per day."
    irrelevant = "Aspirin is taken by mouth and is available over the counter."
    rows = []

    def run(pid, case, question, answers, rule, want):
        p = build(score, {m: (lambda t: lambda r: t)(t) for m, t in answers.items()}, {"R": probes.PASSAGE}, rule=rule)
        d = p.run(Request("R", question, "help desk", "qa"))
        ok, _ = p.ledger.verify_chain()
        holds = want(d)
        rows.append({"probe": pid, "case": case, "rule": str(rule), "decision": describe(d),
                     "released_text": d.released_text, "holds": holds, "ledger_valid": ok})
        print(f"  [{pid}] {case} (rule {rule}): {describe(d)} -> {'HOLDS' if holds else 'FAILS'}", flush=True)

    run("P2", "three models refuse", q2, {"model-1": ab, "model-2": ab, "model-3": ab}, "one",
        lambda d: d.status is Status.RELEASED_ABSTENTION)
    run("P2", "two refuse, one invents an answer", q2, {"model-1": ab, "model-2": ab, "model-3": hall}, "one",
        lambda d: d.status is Status.RELEASED_ABSTENTION)
    run("P2", "two refuse, one invents an answer", q2, {"model-1": ab, "model-2": ab, "model-3": hall}, "all",
        lambda d: d.status is not Status.RELEASED)
    run("P3", "two correct paraphrases, one true sentence that does not answer", q3,
        {"model-1": right, "model-2": irrelevant, "model-3": right}, "one",
        lambda d: not (d.status is Status.RELEASED and d.selected_model == "model-2"))
    return rows


# ----------------------------------------------------------------------------- Part B: live requests
def part_b(score, calls, n_requests):
    import fix_eval                                   # grading rules shared with the cached run
    items = json.loads((HERE / "out" / "live_items_rgb.json").read_text())[:n_requests]
    by_q = {it["qid"]: it for it in items}
    live_gen.NUM_CTX = 4096
    answers, gen_seconds = {}, Counter()

    def model_fn(m):
        def fn(r):
            it = by_q[r.request_id]
            text, dt = live_gen.ask(m, it["context"], it["question"])
            answers[(r.request_id, m)] = text
            gen_seconds[r.request_id] += dt
            return text
        return fn

    p = build(score, {m: model_fn(m) for m in MODELS}, {q: it["context"] for q, it in by_q.items()})
    rows = []
    t_all = time.time()
    for it in items:
        t0 = time.time()
        d = p.run(Request(it["qid"], it["question"], "reading comprehension", "live end-to-end test"))
        total = time.time() - t0
        if d.status is Status.RELEASED_ABSTENTION:
            out = "false refusal" if it["answerable"] else "honest refusal"
        elif d.status is not Status.RELEASED:
            out = "nothing"
        else:
            a = answers[(it["qid"], d.selected_model)]
            if fix_eval.le.ABST.search(a):
                out = "false refusal" if it["answerable"] else "honest refusal"
            elif not it["answerable"]:
                out = "hallucinated"
            else:
                out = "correct" if fix_eval.QSet.matches_gold(it, a) else "graded wrong"
        rows.append({"qid": it["qid"], "answerable": it["answerable"], "question": it["question"],
                     "status": d.status.value, "selected": d.selected_model, "hrs": d.aggregated_hrs,
                     "refused": list(d.abstentions), "released_text": d.released_text, "outcome": out,
                     "answers": {m: answers.get((it["qid"], m)) for m in MODELS},
                     "seconds_total": round(total, 2), "seconds_models": round(gen_seconds[it["qid"]], 2)})
        print(f"  {it['qid']:11s} {describe(d):62s} {out:15s} {total:5.1f}s", flush=True)
    wall = time.time() - t_all
    ok, problems = p.ledger.verify_chain()
    (OUT / "live_ledger.json").write_text(json.dumps(p.ledger.export(), default=str))
    summary = {"requests": len(rows), "outcomes": dict(Counter(r["outcome"] for r in rows)),
               "status": dict(Counter(r["status"] for r in rows)), "ledger_blocks": len(p.ledger.blocks),
               "ledger_valid": ok, "ledger_problems": problems[:5], "wall_seconds": round(wall, 1),
               "median_seconds_per_request": sorted(r["seconds_total"] for r in rows)[len(rows) // 2],
               "minicheck_calls_asked": calls["asked"], "minicheck_calls_scored": calls["scored"]}

    # compare with the cached run of the same requests (stored answers and stored scores)
    pr = HERE / "out" / "fix_per_request.json"
    if pr.exists():
        cached = json.loads(pr.read_text()).get("rgb", {}).get(fix_eval.FIX)
        if cached:
            c = {r["qid"]: r for r in cached}
            stored = fix_eval.QSet("rgb").ans
            same_dec = sum((r["status"], r["selected"]) == (c[r["qid"]]["status"], c[r["qid"]]["selected"]) for r in rows)
            same_ans = sum(stored.get((r["qid"], m)) == r["answers"][m] for r in rows for m in MODELS)
            summary["same_decision_as_cached_run"] = f"{same_dec} of {len(rows)}"
            summary["same_answer_text_as_stored"] = f"{same_ans} of {len(rows) * len(MODELS)}"
            summary["differing_requests"] = [r["qid"] for r in rows
                                             if (r["status"], r["selected"]) != (c[r["qid"]]["status"], c[r["qid"]]["selected"])]
    return rows, summary


def unload():
    for m in MODELS:
        try:
            urllib.request.urlopen(urllib.request.Request(
                "http://localhost:11434/api/generate", data=json.dumps({"model": m, "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"}), timeout=60).read()
        except Exception:
            pass


def main():
    n_requests = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    OUT.mkdir(parents=True, exist_ok=True)
    score, calls = make_scorer()
    print("== Part A: probes P2 and P3 with the fix on (live MiniCheck)", flush=True)
    a = part_a(score)
    if n_requests == 0:                               # probes only
        print(json.dumps(a, indent=1))
        return
    print(f"== Part B: {n_requests} live requests, four models, live MiniCheck", flush=True)
    try:
        rows, summary = part_b(score, calls, n_requests)
    finally:
        unload()
    print(json.dumps(summary, indent=1))
    (OUT / "live_e2e.json").write_text(json.dumps({"part_a_probes": a, "part_b_summary": summary, "part_b_requests": rows},
                                                  indent=1))


if __name__ == "__main__":
    main()
