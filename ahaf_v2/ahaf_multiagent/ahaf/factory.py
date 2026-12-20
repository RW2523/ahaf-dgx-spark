"""Convenience builder: creates and registers n evaluators, approvers and verifiers with Ed25519 identities."""
from __future__ import annotations

from typing import Optional

from .agents import Evaluator, PolicyApprover, Verifier
from .crypto import Identity, Registry
from .grounding import ContextValidator, GroundingLayer, KnowledgeBase
from .ledger import Ledger
from .pipeline import AHAFConfig, AHAFPipeline, QuorumPolicy

FAMILIES = ["exact", "normalized", "token"]


def build_pipeline(kb: KnowledgeBase, generators: list, approver_limit: float = 40.0,
                   verifier_limit: float = 40.0, policy: Optional[QuorumPolicy] = None,
                   config: Optional[AHAFConfig] = None, evaluator_families: Optional[list[str]] = None,
                   ledger: Optional[Ledger] = None) -> AHAFPipeline:
    n = len(generators)
    config = config or AHAFConfig()
    if evaluator_families is None:
        evaluator_families = [FAMILIES[i % len(FAMILIES)] for i in range(n)]
        if n > len(FAMILIES):   # more evaluators than built-in families: diversity cannot be enforced
            config.require_distinct_evaluator_families = False
    registry = ledger.registry if ledger else Registry()
    ledger = ledger or Ledger(registry)

    def ident(name, role):
        i = Identity(name, role)
        registry.register(i)
        return i

    evaluators = [Evaluator(ident(f"evaluator-{i + 1}", "evaluator"), family=evaluator_families[i]) for i in range(n)]
    approvers = [PolicyApprover(ident(f"approver-{i + 1}", "approver"), max_hrs=approver_limit) for i in range(n)]
    verifiers = [Verifier(ident(f"verifier-{i + 1}", "verifier"), max_hrs=verifier_limit) for i in range(n)]
    grounding = GroundingLayer(kb, ContextValidator())
    return AHAFPipeline(grounding, generators, evaluators, approvers, verifiers, ledger, policy, config)
