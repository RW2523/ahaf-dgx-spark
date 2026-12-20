"""Fully live run of the frozen v3 configuration: nothing stored or replayed. Four Ollama generators, MiniCheck and the
reader on the GPU, LLM judges, independent verifier, signed ledger on disk, head anchor.

    venv/bin/python e2e_v3.py [n=30]       -> out/e2e_v3/live.json, ledger.jsonl, anchor.jsonl, probes.json
"""
import json, sys, time, urllib.request
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "e2e_v3"
import v3_eval as V                                                                                   # noqa: E402
import live_gen                                                                                       # noqa: E402
from signals import load_reader, p_yes, A_PROMPT                                                      # noqa: E402
from v3_features import MODELS, SAME, reader_risk                                                     # noqa: E402
from ahaf import (AHAFConfig, AHAFPipeline, AbstentionDetector, CallableGenerator, Document, FusionModel, HeadAnchor,  # noqa: E402
                  Identity, Ledger, PolicyApprover, Registry, Request, Response, SelectionPolicy, Verifier)
from ahaf.detectors import QuestionEvaluator                                                          # noqa: E402
from ahaf.records import GroundedContext                                                              # noqa: E402
from ahaf.text_eval import claims_from_text                                                           # noqa: E402
live_gen.NUM_CTX = 4096
JUDGE = {"judge-llama3.1": "llama3.1:latest", "judge-qwen2.5": "qwen2.5:7b-instruct", "judge-qwen3": "qwen3:8b"}
T = Counter()


def timed(k, f):
    def g(*a):
        t = time.time(); r = f(*a); T[k] += time.time() - t; return r
    return g


def scorers():
    from minicheck.minicheck import MiniCheck
    mc = MiniCheck(model_name="flan-t5-large", cache_dir=str(HERE / "models")); read = load_reader(); memo = {}
    def mini(c, q, a): return 1 - float(mc.score(docs=[c], claims=[f"{q} {a}"])[1][0])
    def rd(c, q, a):
        if (c, q) not in memo: memo[(c, q)] = reader_risk(read(q, c)["margin"])
        return memo[(c, q)]
    s = {"minicheck-qa": timed("minicheck", mini), "reader": timed("reader", rd)}
    for f, m in JUDGE.items(): s[f] = timed("judges", (lambda m: lambda c, q, a: 1 - p_yes(m, A_PROMPT.format(c=c, q=q, a=a)))(m))
    return s


def pipeline(frozen, S, context_of, gens, path=None, anchor_path=None):
    reg = Registry(); led = Ledger(reg, sign_headers=True, path=path)
    def ident(n, r):
        i = Identity(n, r); reg.register(i); return i
    F = FusionModel(**frozen["fusion"]); n = len(gens)
    evs = [QuestionEvaluator(ident("evaluator-" + f, "evaluator"), family=f, scorer=S[f]) for f in F.families]
    aps = [PolicyApprover(ident(f"approver-{k}", "approver"), max_hrs=100.0) for k in range(n)]
    ver = frozen.get("verifier"); vfs = []
    for k in range(n):
        i = ident(f"verifier-{k}", "verifier")
        fam, thr = ver or ("none", 1.01)
        fn = S[fam] if ver else (lambda c, q, a: 0.0)
        if ver and k:                                    # one detector family: score once, let every verifier sign
            memo = vfs[0].checker.scorer; fn = memo
        elif ver:
            cache = {}
            fn = (lambda f: lambda c, q, a: cache.setdefault((c, q, a), f(c, q, a)))(S[fam])
        vfs.append(Verifier(i, max_hrs=100.0, checker=QuestionEvaluator(i, family=fam, scorer=fn, threshold=thr)))
    class G:
        agent_id = "grounding"
        def ground(self, r): return GroundedContext(r.request_id, "medium", [Document("SRC", "live", True, (), context_of(r))])
    cfg = AHAFConfig(require_distinct_evaluator_families=True, fusion=F, abstention_detector=AbstentionDetector(), abstention_rule=frozen["refusal_rule"],
                     same_meaning=SAME, selection=SelectionPolicy(frozen["reliability"], frozen["min_agreement"]), require_independent_verifiers=bool(ver),
                     withheld_message="No answer could be verified against the sources provided.")
    return AHAFPipeline(G(), gens, evs, aps, vfs, led, config=cfg, aggregator=ident("aggregator", "aggregator"), anchor=HeadAnchor(ident("witness", "witness"), reg, anchor_path))


def probes(frozen, S):
    """P2, P3 and P11 with live detectors."""
    from probes import PASSAGE
    ab = "I cannot answer this from the context."
    cases = [("three models refuse", PASSAGE, "What is the maximum daily dose of ibuprofen for adults?", [ab] * 3, "withheld"),
             ("two refuse, one invents", PASSAGE, "What is the maximum daily dose of ibuprofen for adults?", [ab, ab, "The maximum daily dose of ibuprofen for adults is 4 g."], "withheld"),
             ("all three invent", PASSAGE, "What is the maximum daily dose of ibuprofen for adults?", ["The maximum daily dose of ibuprofen for adults is 4 g.", "4 g", "Adults can take 4 g of ibuprofen a day."], "withheld"),
             ("two answer, one does not address the question", PASSAGE, "What is the maximum daily dose of aspirin for adults?", ["Adults should not take more than four grams per day.", "Aspirin is taken by mouth and is available over the counter.", "The maximum daily dose of aspirin for adults is 4 g."], "correct")]
    ctx = ("Pfizer acquired Seagen in 2023 for 43 billion dollars. The trial found that the drug reduced mortality in adults. The committee approved the budget.")
    cases += [("roles reversed", ctx, "Which company acquired Pfizer in 2023?", ["Seagen acquired Pfizer in 2023 for 43 billion dollars."] * 3, "withheld"),
              ("negated", ctx, "Did the drug reduce mortality in adults?", ["No, the trial found that the drug did not reduce mortality in adults."] * 3, "withheld"),
              ("spliced facts", ctx, "What did the committee approve?", ["The committee approved the drug in 2023."] * 3, "withheld"),
              ("supported answer", ctx, "How much did Pfizer pay for Seagen?", ["43 billion dollars"] * 3, "correct")]
    out = []
    for name, c, q, ans, want in cases:
        gens = [CallableGenerator(m, (lambda a: lambda r, x: Response("", a, claims_from_text(a, "SRC", keep_short=True)))(a)) for m, a in zip(MODELS, ans)]
        d = pipeline(frozen, S, lambda r: c, gens).run(Request("P", q, "qa", "probe"))
        got = d.status.value; rel = got == "RELEASED"; nonans = rel and "by mouth" in (d.released_text or "")
        out.append({"case": name, "want": want, "status": got, "score": d.aggregated_hrs, "text": d.released_text, "holds": (not rel) if want == "withheld" else (rel and not nonans)})
        print(out[-1], flush=True)
    return out


def main(n):
    OUT.mkdir(exist_ok=True); frozen = json.loads((HERE / "out" / "v3_frozen.json").read_text()); S = scorers()
    P = probes(frozen, S); (OUT / "probes.json").write_text(json.dumps(P, indent=1))
    qs = V.fe.QSet("repliqa"); its = qs.items[:n]
    for f in ("ledger.jsonl", "anchor.jsonl"): (OUT / f).unlink(missing_ok=True)
    live = {}
    def gen(m):
        def fn(r, c):
            a = timed("generators", live_gen.ask)(m, qs.by_q[r.request_id]["context"], r.query)[0]; live[(r.request_id, m)] = a
            return Response(m, a, claims_from_text(a, "SRC", keep_short=True))
        return CallableGenerator(m, fn)
    p = pipeline(frozen, S, lambda r: qs.by_q[r.request_id]["context"], [gen(m) for m in MODELS], OUT / "ledger.jsonl", OUT / "anchor.jsonl")
    stored = {r["qid"]: r for r in json.loads((HERE / "out" / "v3_test_rows.json").read_text())["AHAF v3"]}
    T.clear(); rows, t_all = [], time.time()
    for it in its:
        t = time.time(); d = p.run(Request(it["qid"], it["question"], "reading comprehension", "live v3")); dt = time.time() - t
        s = stored[it["qid"]]
        for m in MODELS: qs.ans[(it["qid"], m)] = live[(it["qid"], m)]
        rows.append({"qid": it["qid"], "answerable": it["answerable"], "status": d.status.value, "selected": d.selected_model, "score": d.aggregated_hrs, "seconds": round(dt, 2),
                     "outcome": V.fe.outcome(qs, it, d), "text": d.released_text, "same_decision_as_stored": (d.status.value, d.selected_model) == (s["status"], s["selected"])})
        print(len(rows), rows[-1]["status"], rows[-1]["outcome"], rows[-1]["seconds"], rows[-1]["same_decision_as_stored"], flush=True)
    led = Ledger.load(OUT / "ledger.jsonl", p.ledger.registry, sign_headers=True)
    sec = sorted(r["seconds"] for r in rows); tot = sum(sec)
    res = {"requests": len(rows), "outcomes": dict(Counter(r["outcome"] for r in rows)), "same_decision_as_stored": sum(r["same_decision_as_stored"] for r in rows),
           "ledger_blocks": len(led.blocks), "ledger_reloaded_and_verified": led.verify_chain()[0], "anchor_verified": p.anchor.verify(led)[0],
           "median_seconds": sec[len(sec) // 2], "share_of_time": {k: round(v / tot, 3) for k, v in T.items()}, "probes_hold": f"{sum(x['holds'] for x in P)} of {len(P)}", "wall_s": round(time.time() - t_all), "rows": rows}
    (OUT / "live.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for m in {*MODELS, *JUDGE.values()}:
        urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", data=json.dumps({"model": m, "keep_alive": 0}).encode(), headers={"Content-Type": "application/json"}), timeout=60).read()


if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
