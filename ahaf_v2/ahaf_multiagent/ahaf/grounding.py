"""Stages 1-3: requester input, context validation (risk classification, source checks), grounding (retrieval)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .records import Document, GroundedContext, Request

HIGH_RISK_TERMS = {"medical", "clinical", "dosage", "diagnosis", "legal", "contract", "financial",
                   "investment", "safety", "patient"}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class KnowledgeBase:
    def __init__(self, documents: list[Document]) -> None:
        ids = [d.doc_id for d in documents]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate document ids in knowledge base")
        self.documents = list(documents)

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        """Rank documents by token overlap between the query and the document's facts."""
        q = _tokens(query)
        scored = []
        for d in self.documents:
            text = " ".join(f"{f.subject} {f.attribute} {f.value}" for f in d.facts)
            overlap = len(q & _tokens(text))
            if overlap:
                scored.append((overlap, d.doc_id, d))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [d for _, _, d in scored[:top_k]]


@dataclass
class ContextValidator:
    """Stage 2: classifies risk and validates sources (only trusted sources pass)."""
    agent_id: str = "context-validator"

    def classify_risk(self, req: Request) -> str:
        if req.declared_risk == "high" or _tokens(req.query + " " + req.use_case) & HIGH_RISK_TERMS:
            return "high"
        return req.declared_risk

    def validate_sources(self, docs: list[Document]) -> list[Document]:
        return [d for d in docs if d.trusted]


@dataclass
class GroundingLayer:
    """Stage 3: RAG lookup, knowledge-base validation and attribution. Produces ONE context for all generators."""
    kb: KnowledgeBase
    validator: ContextValidator
    top_k: int = 5
    agent_id: str = "grounding-layer"

    def ground(self, req: Request) -> GroundedContext:
        risk = self.validator.classify_risk(req)
        docs = self.validator.validate_sources(self.kb.retrieve(req.query, self.top_k))
        return GroundedContext(request_id=req.request_id, risk_class=risk, documents=docs)
