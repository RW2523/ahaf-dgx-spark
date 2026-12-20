"""AHAF test bench core: every operation of the web app, with no web framework.

Used by server.py (FastAPI, local) and by the static build, where the same code runs in the browser under
Pyodide. All results come from the unmodified `ahaf` package.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "ahaf_multiagent" if (ROOT / "ahaf_multiagent").exists() else ROOT.parent / "ahaf_src" / "ahaf_multiagent"
sys.path.insert(0, str(PKG))

from ahaf import (AHAFConfig, AHAFPipeline, Claim, Document, Evaluator, HRSComponents, Identity,  # noqa: E402
                  KnowledgeBase, Ledger, PolicyApprover, QuorumPolicy, ReasoningStep, Registry, Request,
                  RiskLevel, ScriptedGenerator, Verifier, hrs)
from ahaf.agents import CallableGenerator  # noqa: E402
from ahaf.crypto import canonical, sha256  # noqa: E402
from ahaf.grounding import ContextValidator, GroundingLayer  # noqa: E402
from ahaf.records import Evaluation, GroundedContext, Response, Verdict  # noqa: E402
from ahaf.text_eval import TextEvaluator, claims_from_text  # noqa: E402
import simulate as sim  # noqa: E402  (ahaf_multiagent/simulate.py)


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


MAX_N = 5
FAMILIES = ["exact", "normalized", "token"]
TEXT_FAMILIES = ["number", "entity", "overlap"]
LOCK = threading.Lock()


@dataclass
class FaultyEvaluator(Evaluator):
    """A broken detector: ignores the evidence and reports fixed components (same idea as tests/helpers.py)."""
    fixed: HRSComponents = None

    def evaluate(self, resp, ctx):
        return Evaluation(self.agent_id, self.family + " (faulty)", resp.model_id,
                          [Verdict.NO_COVERAGE] * len(resp.claims), self.fixed, hrs(self.fixed))


class State:
    """One permissioned registry and one ledger shared by every request run from the browser."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.registry = Registry()
        self.ledger = Ledger(self.registry)
        self.ids = {}
        for role in ("evaluator", "approver", "verifier"):
            self.ids[role] = []
            for i in range(MAX_N):
                ident = Identity(f"{role}-{i + 1}", role)
                self.registry.register(ident)
                self.ids[role].append(ident)
        self.counter = 0
        self.backup = None          # ledger blocks before tampering
        self.tamper_log = []

    def next_id(self) -> str:
        self.counter += 1
        return f"REQ-{self.counter:03d}"


S = State()


# ---------------------------------------------------------------------------------------------- helpers
def block_dict(b) -> dict:
    return {"index": b.index, "timestamp": b.timestamp, "record_type": b.record_type, "request_id": b.request_id,
            "author": b.author, "payload": b.payload, "signed": bool(b.signature), "hash": b.hash,
            "prev_hash": b.prev_hash}


def summarize(pipe: AHAFPipeline, rid: str, decision, t0: float, dropped: list, mode: str) -> dict:
    L = pipe.ledger
    recs = L.records(rid)
    by = lambda t: [b.payload for b in recs if b.record_type == t]  # noqa: E731
    responses = by("RESPONSE")
    evals = by("EVALUATION")
    agg = (by("AGGREGATE") or [{}])[0]
    ctx = (by("CONTEXT") or [{}])[0]
    models = []
    for r in responses:
        mine = [e for e in evals if e["model_id"] == r["model_id"]]
        models.append({"model_id": r["model_id"], "text": r["text"], "claims": r["claims"], "evaluations": mine,
                       "median_hrs": agg.get("median_hrs", {}).get(r["model_id"])})
    ok, problems = L.verify_chain()
    return {
        "mode": mode, "request_id": rid, "decision": decision.to_dict(), "n": pipe.n,
        "context": {"risk_class": ctx.get("risk_class"), "documents": ctx.get("documents", []), "dropped": dropped},
        "models": models, "aggregate": agg,
        "votes": by("VOTE"), "decision_record": (by("DECISION") or [None])[0],
        "attestations": by("ATTESTATION"), "exceptions": by("EXCEPTION"), "final": (by("FINAL") or [None])[0],
        "blocks": [block_dict(b) for b in recs],
        "chain": {"ok": ok, "problems": problems, "total_blocks": len(L.blocks)},
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def agents(n: int, body: dict, evaluators: list):
    cfg = body.get("config", {})
    a_lim = float(cfg.get("approver_limit", 40.0))
    v_lim = float(cfg.get("verifier_limit", 40.0))
    strict = bool(cfg.get("strict_approver", False))
    approvers = [PolicyApprover(S.ids["approver"][i], max_hrs=a_lim, reject_on_flags=(strict and i == 0))
                 for i in range(n)]
    policy = QuorumPolicy()
    if cfg.get("critical_rule") == "all":
        policy.rules[RiskLevel.CRITICAL] = "all"
    config = AHAFConfig(require_distinct_evaluator_families=False,
                        verifier_rule=cfg.get("verifier_rule", "majority"))
    faulty = cfg.get("faulty_evaluator")
    if faulty not in (None, "", -1) and 0 <= int(faulty) < n:
        i = int(faulty)
        evaluators[i] = FaultyEvaluator(S.ids["evaluator"][i], family=evaluators[i].family,
                                        fixed=HRSComponents(G=100.0, F=0.0, Q=100.0, C=100.0))
    return approvers, policy, config, v_lim


def guard_ledger() -> None:
    if S.backup is not None:
        raise ApiError(409, "The ledger has been tampered with. Restore it on the Ledger tab before running "
                                 "new requests.")


def clean(s, limit=4000) -> str:
    return str(s if s is not None else "").strip()[:limit]


# ---------------------------------------------------------------------------------------------- pipeline runs
def run_structured(body: dict):
    """Fig. 6 flow on atomic (subject, attribute, value) claims checked against a knowledge base."""
    with LOCK:
        guard_ledger()
        models = body.get("models") or []
        n = len(models)
        if not 1 <= n <= MAX_N:
            raise ApiError(400, f"Between 1 and {MAX_N} models are needed.")
        try:
            docs = [Document(clean(d["doc_id"]), clean(d.get("source", "")), bool(d.get("trusted", True)),
                             tuple(Claim(clean(f["subject"]), clean(f["attribute"]), clean(f["value"]))
                                   for f in d.get("facts", []) if clean(f.get("subject")) and clean(f.get("attribute"))))
                    for d in body.get("kb", []) if clean(d.get("doc_id"))]
            kb = KnowledgeBase(docs)
            gens = []
            for m in models:
                claims = [Claim(clean(c["subject"]), clean(c["attribute"]), clean(c["value"]),
                                clean(c.get("citation")) or None)
                          for c in m.get("claims", []) if clean(c.get("subject")) and clean(c.get("attribute"))]
                steps = [ReasoningStep(tuple(int(p) for p in s["premises"]), int(s["conclusion"]))
                         for s in m.get("reasoning", [])
                         if all(0 <= int(i) < len(claims) for i in [*s["premises"], s["conclusion"]])]
                gens.append(ScriptedGenerator(clean(m["model_id"]) or f"model-{len(gens) + 1}", claims,
                                              reasoning=steps))
            r = body.get("request", {})
            req = Request(S.next_id(), clean(r.get("query")), clean(r.get("use_case")),
                          clean(r.get("business_purpose")), clean(r.get("declared_risk")) or "medium")
            evaluators = [Evaluator(S.ids["evaluator"][i], family=FAMILIES[i % 3]) for i in range(n)]
            approvers, policy, config, v_lim = agents(n, body, evaluators)
            verifiers = [Verifier(S.ids["verifier"][i], max_hrs=v_lim) for i in range(n)]
            grounding = GroundingLayer(kb, ContextValidator())
            pipe = AHAFPipeline(grounding, gens, evaluators, approvers, verifiers, S.ledger, policy, config)
        except (KeyError, ValueError, TypeError) as e:
            raise ApiError(400, f"Invalid input: {e}")
        retrieved = kb.retrieve(req.query, grounding.top_k)
        dropped = [{"doc_id": d.doc_id, "source": d.source, "reason": "untrusted source"}
                   for d in retrieved if not d.trusted]
        dropped += [{"doc_id": d.doc_id, "source": d.source, "reason": "not retrieved for this query"}
                    for d in docs if d not in retrieved]
        t0 = time.perf_counter()
        decision = pipe.run(req)
        return summarize(pipe, req.request_id, decision, t0, dropped, "claims")


def run_text(body: dict):
    """Fig. 6 flow on free text: each answer is split into sentences, and each sentence is checked against the
    context passage by the model-free families number / entity / overlap (ahaf.text_eval)."""
    with LOCK:
        guard_ledger()
        answers = [a for a in (body.get("answers") or []) if clean(a.get("text"), 20000)]
        n = len(answers)
        context = clean(body.get("context"), 60000)
        if not context:
            raise ApiError(400, "A context passage is needed.")
        if not 1 <= n <= MAX_N:
            raise ApiError(400, f"Between 1 and {MAX_N} answers are needed.")
        names = []
        for i, a in enumerate(answers):
            name = clean(a.get("model_id")) or f"model-{i + 1}"
            names.append(name if name not in names else f"{name}-{i + 1}")
        r = body.get("request", {})
        req = Request(S.next_id(), clean(r.get("query")), clean(r.get("use_case")) or "free-text check",
                      clean(r.get("business_purpose")), clean(r.get("declared_risk")) or "medium")
        doc = Document("SRC", "provided context", True, (), context)
        validator = ContextValidator()

        class Grounding:
            agent_id = "grounding-layer"

            def ground(self, rq):
                return GroundedContext(rq.request_id, validator.classify_risk(rq), [doc])

        def gen(i):
            return CallableGenerator(names[i], lambda rq, ctx, i=i: Response(
                names[i], clean(answers[i]["text"], 20000), claims_from_text(clean(answers[i]["text"], 20000), "SRC")))

        evaluators = [TextEvaluator(S.ids["evaluator"][i], family=TEXT_FAMILIES[i % 3]) for i in range(n)]
        approvers, policy, config, v_lim = agents(n, body, evaluators)
        verifiers = [Verifier(S.ids["verifier"][i], max_hrs=v_lim,
                              checker=TextEvaluator(S.ids["verifier"][i], family=TEXT_FAMILIES[i % 3]))
                     for i in range(n)]
        try:
            pipe = AHAFPipeline(Grounding(), [gen(i) for i in range(n)], evaluators, approvers, verifiers, S.ledger,
                                policy, config)
        except ValueError as e:
            raise ApiError(400, f"Invalid input: {e}")
        t0 = time.perf_counter()
        decision = pipe.run(req)
        return summarize(pipe, req.request_id, decision, t0, [], "text")


# ---------------------------------------------------------------------------------------------- ledger
def ledger_view() -> dict:
    ok, problems = S.ledger.verify_chain()
    return {"blocks": [block_dict(b) for b in S.ledger.blocks], "ok": ok, "problems": problems,
            "tampered": S.backup is not None, "tamper_log": S.tamper_log,
            "agents": [{"agent_id": i.agent_id, "role": i.role, "public_key": i.public_key_b64}
                       for role in S.ids.values() for i in role]}


def get_ledger():
    with LOCK:
        return ledger_view()


def tamper(body: dict):
    """Change the stored ledger the way an attacker with write access to the storage could, then re-verify."""
    with LOCK:
        blocks = S.ledger.blocks
        idx, mode = int(body.get("index", -1)), body.get("mode", "edit")
        if not 0 <= idx < len(blocks):
            raise ApiError(400, "No such block.")
        if S.backup is None:
            S.backup = copy.deepcopy(blocks)
        b = blocks[idx]
        if mode == "delete":
            del blocks[idx]
            what = f"block {idx} ({b.record_type}) deleted"
        elif mode in ("edit", "rehash"):
            p = dict(b.payload)
            if "hrs" in p:
                what = f"HRS changed from {p['hrs']} to 0.0"
                p["hrs"] = 0.0
            elif "status" in p:
                what = f"status changed from {p['status']} to RELEASED"
                p["status"] = "RELEASED"
            elif "approve" in p:
                what = f"vote changed from {'approve' if p['approve'] else 'reject'} to approve"
                p["approve"] = True
            elif "confirmed" in p:
                what = "attestation changed to confirmed"
                p["confirmed"], p["findings"] = True, []
            else:
                what = "a field was added to the payload"
                p["edited_after_the_fact"] = True
            b.payload = p
            what = f"block {idx} ({b.record_type}): {what}"
            if mode == "rehash":
                b.hash = sha256(canonical(b.header()))
                what += ", and the block's own hash was recomputed to hide the edit"
        else:
            raise ApiError(400, "Unknown tamper mode.")
        S.tamper_log.append(what)
        return ledger_view()


def restore():
    with LOCK:
        if S.backup is not None:
            S.ledger.blocks = S.backup
            S.backup, S.tamper_log = None, []
        return ledger_view()


def reset():
    with LOCK:
        S.reset()
        return ledger_view()


def export():
    with LOCK:
        return S.ledger.export()


# ---------------------------------------------------------------------------------------------- simulation
SCENARIOS = {"independent": (False, False), "correlated": (True, False), "shared": (False, True)}
SIM_LOCK = threading.Lock()


def simulate(body: dict):
    """One row of simulate.py: `run(n, correlated, shared_error, requests, seed)` with the given probabilities."""
    try:
        corr, shared = SCENARIOS[body["scenario"]]
        n, requests, seed = int(body["n"]), int(body.get("requests", 400)), int(body.get("seed", 1))
        pc, pi, pm = (float(body.get(k, d)) for k, d in
                      (("p_contradict", 0.08), ("p_invent", 0.20), ("p_miss", 0.30)))
    except (KeyError, ValueError, TypeError) as e:
        raise ApiError(400, f"Invalid input: {e}")
    if not (1 <= n <= MAX_N and 10 <= requests <= 2000 and all(0 <= p <= 1 for p in (pc, pi, pm))):
        raise ApiError(400, "n must be 1-5, requests 10-2000, probabilities 0-1.")
    with SIM_LOCK:
        base_cls = sim.MissingChecker
        saved = (sim.P_CONTRADICT, sim.P_INVENT, base_cls)

        @dataclass
        class Checker(base_cls):
            p_miss: float = pm

        sim.P_CONTRADICT, sim.P_INVENT, sim.MissingChecker = pc, pi, Checker
        try:
            t0 = time.perf_counter()
            out = sim.run(n, corr, shared, requests, seed)
        finally:
            sim.P_CONTRADICT, sim.P_INVENT, sim.MissingChecker = saved
    return {**out, "scenario": body["scenario"], "n": n, "requests": requests,
            "seconds": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------------------------- tests + results
def run_tests(body=None):
    t0 = time.perf_counter()
    args = ["-v", "--no-header", "-p", "no:cacheprovider", "tests"]
    if sys.platform == "emscripten":          # in the browser: no subprocesses, run pytest in-process
        import contextlib, io, os, pytest
        buf, cwd = io.StringIO(), os.getcwd()
        os.chdir(PKG)
        try:
            with contextlib.redirect_stdout(buf):
                rc = int(pytest.main(args))
        finally:
            os.chdir(cwd)
        out = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())
    else:
        p = subprocess.run([sys.executable, "-m", "pytest", *args], cwd=PKG, capture_output=True, text=True,
                           timeout=300)
        rc, out = p.returncode, p.stdout
    tests = [{"file": m[0], "name": m[1], "outcome": m[2]}
             for m in re.findall(r"^tests/(\S+?)::(\S+) (PASSED|FAILED|ERROR|SKIPPED)", out, re.M)]
    tail = [l for l in out.strip().splitlines() if l.strip()][-1:] or [""]
    return {"returncode": rc, "tests": tests, "summary": tail[0].strip("= "),
            "seconds": round(time.perf_counter() - t0, 2), "output": out[-6000:] if rc else ""}


def results(body=None):
    return json.loads((ROOT / "data" / "results.json").read_text())


def health(body=None):
    return {"ok": True, "ledger_blocks": len(S.ledger.blocks), "runtime": sys.platform}


def _noarg(fn):
    return lambda body=None: fn()


ROUTES = {
    "/api/run": run_structured, "/api/run_text": run_text, "/api/ledger": _noarg(get_ledger),
    "/api/ledger/tamper": tamper, "/api/ledger/restore": _noarg(restore), "/api/ledger/reset": _noarg(reset),
    "/api/ledger/export": _noarg(export), "/api/simulate": simulate, "/api/tests": run_tests,
    "/api/results": results, "/api/health": health,
}


def dispatch(path: str, body_json: str = "") -> str:
    """Single entry point used by the in-browser (Pyodide) build: returns {"status": int, "body": ...} as JSON."""
    try:
        fn = ROUTES[path]
        return json.dumps({"status": 200, "body": fn(json.loads(body_json) if body_json else {})}, default=str)
    except ApiError as e:
        return json.dumps({"status": e.status, "body": {"detail": e.detail}})
    except KeyError:
        return json.dumps({"status": 404, "body": {"detail": f"unknown route {path}"}})
