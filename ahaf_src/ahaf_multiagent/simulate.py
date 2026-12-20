"""Monte Carlo test of the Fig. 6 design: single-agent (n = 1) versus multi-agent (n = 3, 5).

This is a simulation of the control flow with synthetic generators and detectors. It is NOT an empirical
evaluation of AHAF and its numbers should not be reported as such.

Setup
  * Generators restate the grounded facts but corrupt each value with probability P_CONTRADICT and add an
    invented claim with probability P_INVENT (NoisyGenerator).
  * Imperfect detectors: each evaluator and verifier misses a contradicted claim (calls it SUPPORT) with
    probability P_MISS. Misses are either independent across agents (diverse detector families) or fully
    correlated (all agents share the same blind spot).
  * Scenario "shared KB error": one fact in the knowledge base is itself wrong, so every model repeats it and
    every check passes. Adding agents cannot fix this; it must be fixed in the grounding layer.

Metrics per configuration (REQUESTS requests each)
  released     share of requests whose final status is RELEASED
  wrong        share of requests where a released answer contains a claim that is false in the ground truth
  evals/req    evaluator calls per request (n x n)

    python simulate.py            # default 400 requests per configuration
    python simulate.py --requests 1000 --seed 7
"""
import argparse
import random
from dataclasses import dataclass

from ahaf import Claim, Document, KnowledgeBase, NoisyGenerator, Request, Status, Verdict, build_pipeline
from ahaf.agents import Evaluator

TRUTH = {
    ("AI RMF", "publisher"): "NIST", ("AI RMF", "release year"): "2023",
    ("AI RMF", "functions"): "Govern, Map, Measure, Manage", ("ISO/IEC 42001", "scope"): "AI management system",
    ("ISO/IEC 42001", "year"): "2023", ("NIST AI 600-1", "topic"): "generative AI profile",
}
P_CONTRADICT, P_INVENT, P_MISS = 0.08, 0.20, 0.30


def make_kb(shared_error: bool) -> KnowledgeBase:
    facts = dict(TRUTH)
    if shared_error:
        facts[("AI RMF", "release year")] = "2021"          # wrong in the knowledge base itself
    docs, groups = [], {}
    for (s, a), v in facts.items():
        groups.setdefault(s, []).append(Claim(s, a, v))
    for i, (s, fs) in enumerate(groups.items()):
        docs.append(Document(f"DOC-{i}", "trusted-source", True, tuple(fs)))
    return KnowledgeBase(docs)


@dataclass
class MissingChecker(Evaluator):
    """Detector with a blind spot: a contradicted claim is judged SUPPORT with probability p_miss."""
    p_miss: float = P_MISS
    seed: str = "independent"

    def check_claim(self, claim, ctx):
        v = super().check_claim(claim, ctx)
        if v is Verdict.CONTRADICT:
            rng = random.Random(f"{self.seed}|{ctx.request_id}|{claim.key}|{claim.value}")
            if rng.random() < self.p_miss:
                return Verdict.SUPPORT
        return v


def false_claims(claims) -> int:
    return sum(1 for c in claims if TRUTH.get((c.subject, c.attribute), None) != c.value)


def run(n: int, correlated: bool, shared_error: bool, requests: int, seed: int) -> dict:
    kb = make_kb(shared_error)
    gens = [NoisyGenerator(f"model-{i + 1}", P_CONTRADICT, P_INVENT, seed=seed * 100 + i) for i in range(n)]
    pipe = build_pipeline(kb, gens, approver_limit=40.0, verifier_limit=40.0)
    for i, ev in enumerate(pipe.evaluators):          # swap in imperfect detectors, keep identities
        pipe.evaluators[i] = MissingChecker(ev.identity, family=ev.family,
                                            seed="shared" if correlated else f"ev{i}")
    for i, vf in enumerate(pipe.verifiers):
        vf.checker = MissingChecker(vf.identity, family="normalized",
                                    seed="shared" if correlated else f"vf{i}")
    released = wrong = 0
    for r in range(requests):
        req = Request(f"SIM-{seed}-{n}-{r}", "AI RMF ISO/IEC 42001 NIST AI 600-1 publisher year functions scope topic",
                      use_case="simulation", business_purpose="design test")
        d = pipe.run(req)
        if d.status is Status.RELEASED:
            released += 1
            resp = pipe.ledger.records(req.request_id, "RESPONSE")
            chosen = next(b for b in resp if b.payload["model_id"] == d.selected_model)
            claims = [Claim(**c) for c in chosen.payload["claims"]]
            wrong += false_claims(claims) > 0
    ok, _ = pipe.ledger.verify_chain()
    return {"released": released / requests, "wrong": wrong / requests, "evals": n * n, "chain_ok": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(f"P_CONTRADICT={P_CONTRADICT} per claim, P_INVENT={P_INVENT}, P_MISS={P_MISS}, "
          f"{a.requests} requests per row (simulation, not an empirical result)\n")
    print(f"{'scenario':<34}{'n':>3}{'released':>10}{'wrong':>8}{'evals/req':>11}{'ledger':>8}")
    for label, corr, shared in [("independent detector misses", False, False),
                                ("correlated detector misses", True, False),
                                ("shared knowledge-base error", False, True)]:
        for n in (1, 3, 5):
            m = run(n, corr, shared, a.requests, a.seed)
            print(f"{label:<34}{n:>3}{m['released']:>10.3f}{m['wrong']:>8.3f}{m['evals']:>11}"
                  f"{'ok' if m['chain_ok'] else 'BROKEN':>8}")
        print()


if __name__ == "__main__":
    main()
