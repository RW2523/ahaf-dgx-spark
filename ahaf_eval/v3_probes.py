"""The scenarios the original package failed, re-run with the version 3 options on. Model-free ones only; P2, P3 and P11
need live detectors and are in e2e_v3.py.        python3 v3_probes.py   -> out/v3_probes.json"""
import copy, dataclasses, json, os, statistics, sys, tempfile, time
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ["AHAF_PKG"] = str(HERE.parent / "ahaf_v2" / "ahaf_multiagent")
sys.path.insert(0, str(HERE))
import probes as P                                                          # original scenario builders
from probes import *                                                        # noqa: F401,F403
from ahaf import EvidenceApprover, HeadAnchor, SameMeaning
from ahaf.crypto import canonical, sha256
from ahaf.grounding import ContextValidator, GroundingLayer
OUT = {}


def structured(claims, n, risk="medium", cfg=None, approver=None, sign=False, anchor=False, evaluators=None, kb_=None, path=None):
    reg = Registry(); led = Ledger(reg, sign_headers=sign, path=path)
    def ident(name, role):
        i = Identity(name, role); reg.register(i); return i
    agg = ident("aggregator", "aggregator")
    fams = ["exact", "normalized", "token"]
    evs = [(evaluators[k] if evaluators else Evaluator)(ident(f"evaluator-{k+1}", "evaluator"), family=fams[k % 3]) for k in range(n)]
    aps = [(approver or PolicyApprover)(ident(f"approver-{k+1}", "approver")) for k in range(n)]
    vfs = [Verifier(ident(f"verifier-{k+1}", "verifier")) for k in range(n)]
    cfg = cfg or AHAFConfig(); cfg.require_distinct_evaluator_families = False
    return AHAFPipeline(GroundingLayer(kb_ or kb(), ContextValidator()), [ScriptedGenerator(f"model-{k+1}", claims) for k in range(n)], evs, aps, vfs,
                        led, config=cfg, aggregator=agg, anchor=HeadAnchor(ident("witness", "witness"), reg) if anchor else None)


def p1():
    res = {}
    for name, cfg, ap in [("original", lambda: AHAFConfig(), None),
                          ("unsupported claims block high-risk requests", lambda: AHAFConfig(), lambda i: PolicyApprover(i, block_unsupported="high_risk")),
                          ("verdict floors", lambda: AHAFConfig(verdict_floors=True), None)]:
        c = Counter()
        for s, f in [(5, 1), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (0, 1)]:
            claims = [cite(x) for x in FACTS[:s]] + [fab(i) for i in range(f)]
            for n in (1, 3):
                for risk in ("medium", "high"):
                    d = structured(claims, n, cfg=cfg(), approver=ap).run(req(1, risk)); c[(risk, d.status.value == "RELEASED")] += 1
        res[name] = {r: f"{c[(r, True)]} of {c[(r, True)] + c[(r, False)]} released" for r in ("medium", "high")}
    clean = structured([cite(x) for x in FACTS], 3, cfg=AHAFConfig(verdict_floors=True), approver=lambda i: PolicyApprover(i, block_unsupported="always")).run(req(1, "high"))
    res["fully supported answer, both rules on"] = clean.status.value
    return res


def p4():
    same = SameMeaning(); a = "The maximum daily dose of aspirin for adults is 4 g."
    pairs = {"identical": a, "same fact, reworded": "Adults should take at most 4 g of aspirin per day; the maximum is 4 g.", "different statement": "Aspirin is taken by mouth with food.",
             "different number": "The maximum daily dose of aspirin for adults is 40 g."}
    q = "What is the maximum daily dose of aspirin for adults?"
    out = {}
    for k, b in pairs.items():
        p = text_pipeline(PASSAGE, {"model-1": a, "model-2": b}); p.config.same_meaning = same
        out[k] = p.run(Request("R", q, "help", "qa")).flagged_claims
    return out


def p5():
    """Approvers that see different evidence: does the quorum rule change outcomes now?"""
    import random
    rng, n = random.Random(3), 400
    good = "The maximum daily dose of aspirin for adults is 4 g."; alt = "Aspirin is taken by mouth."; ref = "I cannot answer this from the context."
    from ahaf import AbstentionDetector
    reqs = [[rng.choices([good, alt, ref], [.55, .2, .25])[0] for _ in range(3)] for _ in range(n)]
    out = {}
    for kind in ("identical approvers", "evidence approvers"):
        st = {}
        for rule in ("one", "majority", "all"):
            pol = QuorumPolicy(rules={RiskLevel.LOW: rule, RiskLevel.MODERATE: rule, RiskLevel.HIGH: rule, RiskLevel.CRITICAL: "block", RiskLevel.UNACCEPTABLE: "escalate"})
            s = []
            for r in reqs:
                p = text_pipeline(PASSAGE, {f"m{k}": a for k, a in enumerate(r)}); p.policy = pol
                p.config.abstention_detector = AbstentionDetector(); p.config.abstention_rule = "all"; p.config.same_meaning = SameMeaning()
                if kind == "evidence approvers":
                    p.approvers = [EvidenceApprover(a.identity, v, max_hrs=40.0) for a, v in zip(p.approvers, ("score", "refusals", "agreement"))]
                s.append(p.run(Request("R", "What is the maximum daily dose of aspirin for adults?", "help", "qa")).status.value)
            st[rule] = s
        out[kind] = f"{sum(len({st[r][i] for r in st}) > 1 for i in range(n))} of {n} outcomes change with the quorum rule"
    return out


def p7():
    out = {}
    for agg in ("median", "median_high"):
        leak = []
        for n in (2, 4):
            f = n // 2
            p = structured([fab(i) for i in range(3)], n, cfg=AHAFConfig(score_aggregate=agg), evaluators=[P.Lenient if k < f else Evaluator for k in range(n)])
            p.evaluators = [e for e in p.evaluators]
            d = p.run(req(1)); leak.append(f"n={n}, {f} faulty: {d.status.value} at HRS {d.aggregated_hrs:.0f}")
        out[agg] = leak
    return out


def attacks():
    good = [cite(c) for c in FACTS]; wrong = [cite(FACTS[1]), Claim("aspirin", "max daily dose", "40 g", "D1")]
    res = {}
    for mode in ("original", "signed headers + anchor"):
        s = mode != "original"
        p = structured(good, 3, sign=s, anchor=True)
        p.run(req(1)); p.generators = [ScriptedGenerator(f"model-{j+1}", wrong) for j in range(3)]; p.run(req(2))
        p.generators = [ScriptedGenerator(f"model-{j+1}", good) for j in range(3)]; p.run(req(3))
        def clone():
            n = Ledger(p.ledger.registry, sign_headers=s); n.blocks = [dataclasses.replace(b, payload=copy.deepcopy(b.payload)) for b in p.ledger.blocks]; return n
        def fix(l, i0):
            for i in range(i0, len(l.blocks)):
                b = l.blocks[i]; b.index = i; b.prev_hash = l.blocks[i-1].hash if i else "0" * 64; b.hash = sha256(canonical(b.header()))
        def caught(l):
            return not (l.verify_chain()[0] and (p.anchor.verify(l)[0] if s else True))
        find = lambda l, r, t: next(k for k, b in enumerate(l.blocks) if b.request_id == r and b.record_type == t)
        r = {}
        a = clone(); i = find(a, "R2", "DECISION"); a.blocks[i].payload["status"] = "RELEASED"; r["edit a decision in place"] = caught(a)
        a = clone(); i = find(a, "R2", "EVALUATION"); a.blocks[i].payload["hrs"] = 0.0; fix(a, i); r["edit an evaluation, recompute hashes"] = caught(a)
        a = clone(); i = find(a, "R2", "DECISION"); a.blocks[i].payload["status"] = "RELEASED"; fix(a, i); r["edit a decision, recompute hashes"] = caught(a)
        a = clone(); i = find(a, "R1", "RESPONSE"); a.blocks[i].payload["text"] = "x"; fix(a, i); r["edit an answer, recompute hashes"] = caught(a)
        a = clone(); a.blocks = [b for b in a.blocks if b.request_id != "R3"]; r["delete the last request"] = caught(a)
        a = clone(); a.blocks = [b for b in a.blocks if b.request_id != "R2"]; fix(a, 0); r["delete a middle request, recompute hashes"] = caught(a)
        a = clone()
        for b in [b for b in a.blocks if b.request_id == "R1" and b.record_type == "VOTE"]:
            a.blocks.append(dataclasses.replace(b, request_id="R2"))
        fix(a, len(p.ledger.blocks)); r["replay approval votes on another request"] = caught(a)
        a = clone(); last = a.blocks[-1]
        a.blocks.append(dataclasses.replace(last, record_type="DECISION", request_id="R2", payload={"status": "RELEASED", "approvals": 3}))
        fix(a, len(p.ledger.blocks)); r["append a forged decision"] = caught(a)
        a = clone(); i = find(a, "R3", "FINAL"); a.blocks[i].timestamp -= 86400; fix(a, i); r["backdate a record, recompute hashes"] = caught(a)
        res[mode] = r
        assert not caught(clone()), "an untouched ledger must verify"
    return res


def cost():
    good = [cite(c) for c in FACTS]; out = {}
    with tempfile.TemporaryDirectory() as td:
        for name, kw in [("original ledger", {}), ("signed headers", dict(sign=True)), ("signed headers + anchor", dict(sign=True, anchor=True)),
                         ("signed headers + anchor + disk", dict(sign=True, anchor=True, path=Path(td) / "l.jsonl"))]:
            p = structured(good, 3, **kw); t = []
            for i in range(300):
                t0 = time.perf_counter(); p.run(req(i)); t.append(1000 * (time.perf_counter() - t0))
            t0 = time.perf_counter(); ok = p.ledger.verify_chain()[0]
            out[name] = {"ms_per_request_median": round(statistics.median(t), 2), "blocks_per_request": len(p.ledger.blocks) / 300,
                         "full_verify_ms_per_block": round(1000 * (time.perf_counter() - t0) / len(p.ledger.blocks), 3), "valid": ok}
    return out


def p10():
    allc = [Claim(c.subject, c.attribute, c.value + " wrong", "D1") for c in FACTS]; allf = [fab(i) for i in range(5)]
    out = {}
    for name, cfg in [("original", AHAFConfig), ("rescaled to measured components", lambda: AHAFConfig(rescale_components="GFC")), ("verdict floors", lambda: AHAFConfig(verdict_floors=True))]:
        out[name] = {k: f"HRS {d.aggregated_hrs:.0f}, {d.risk_level.value}, {d.status.value}" for k, d in
                     (("every claim contradicted", structured(allc, 1, cfg=cfg()).run(req(1))), ("every claim invented", structured(allf, 1, cfg=cfg()).run(req(2))))}
    return out


for name, fn in [("P1 unsupported claims", p1), ("P4 cross-model flag", p4), ("P5 quorum", p5), ("P7 faulty evaluators", p7), ("P8 ledger attacks caught", attacks), ("Ledger cost", cost), ("P10 score range", p10)]:
    OUT[name] = fn(); print(name, json.dumps(OUT[name], indent=1))
(HERE / "out" / "v3_probes.json").write_text(json.dumps(OUT, indent=1))
