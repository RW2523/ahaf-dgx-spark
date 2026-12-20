"""Data records shared by all AHAF stages (Section V of the paper)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class Verdict(str, Enum):
    """Claim-level verification state carried through every hand-off (Section V-B)."""
    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    NO_COVERAGE = "NO_COVERAGE"
    UNVERIFIED = "UNVERIFIED"   # a claim whose status is missing is treated as unverified


class RiskLevel(str, Enum):
    """HRS risk bands of Table VI."""
    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    CRITICAL = "Critical"
    UNACCEPTABLE = "Unacceptable"


class Status(str, Enum):
    RELEASED = "RELEASED"
    REJECTED = "REJECTED"                  # quorum not reached
    BLOCKED_REGENERATE = "BLOCKED_REGENERATE"   # Critical band (Table VI)
    BLOCKED_ESCALATED = "BLOCKED_ESCALATED"     # Unacceptable band (Table VI)
    RELEASE_REVOKED = "RELEASE_REVOKED"         # verifiers did not confirm the release
    RELEASED_ABSTENTION = "RELEASED_ABSTENTION"  # enough generators refused: the refusal is what is released


@dataclass(frozen=True)
class Claim:
    """An atomic claim: subject / attribute / value, with an optional citation to a source id."""
    subject: str
    attribute: str
    value: str
    citation: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.subject.strip().lower()}|{self.attribute.strip().lower()}"


@dataclass(frozen=True)
class ReasoningStep:
    """An inference step: the conclusion claim should be entailed by the premise claims."""
    premises: tuple[int, ...]   # indices into Response.claims
    conclusion: int


@dataclass
class Request:
    """Stage 1 (Requester): use case, risk, and business purpose."""
    request_id: str
    query: str
    use_case: str
    business_purpose: str
    declared_risk: str = "medium"      # low / medium / high


@dataclass
class Document:
    doc_id: str
    source: str
    trusted: bool
    facts: tuple[Claim, ...]
    text: str = ""          # raw passage text, used by the template-free text evaluators


@dataclass
class GroundedContext:
    """Output of stages 2-3: one grounded context shared by every generator."""
    request_id: str
    risk_class: str
    documents: list[Document]

    def doc_ids(self) -> set[str]:
        return {d.doc_id for d in self.documents}


@dataclass
class Response:
    """Stage 4 output of one generator model."""
    model_id: str
    text: str
    claims: list[Claim]
    reasoning: list[ReasoningStep] = field(default_factory=list)
    abstained: bool = False     # set at stage 4 when an abstention detector recognises a refusal


@dataclass
class HRSComponents:
    G: float   # source gap (NO_COVERAGE share x 100)
    F: float   # factual error (CONTRADICT share x 100)
    Q: float   # reasoning error (share of non-entailed steps x 100)
    C: float   # missing citations (share x 100)


@dataclass
class Evaluation:
    """Stage 5: one evaluator's assessment of one candidate response."""
    evaluator_id: str
    family: str
    model_id: str
    verdicts: list[Verdict]
    components: HRSComponents
    hrs: float


@dataclass
class Vote:
    approver_id: str
    approve: bool
    reason: str


@dataclass
class Attestation:
    verifier_id: str
    confirmed: bool
    findings: list[str]


@dataclass
class Decision:
    request_id: str
    status: Status
    selected_model: Optional[str]
    aggregated_hrs: Optional[float]
    risk_level: Optional[RiskLevel]
    required_approvals: Optional[int]
    approvals: int
    flagged_claims: list[str]
    claim_status: dict[str, str]
    counts: dict[str, int]
    ledger_head: str
    abstentions: list[str] = field(default_factory=list)   # generator models that refused to answer
    released_text: Optional[str] = None    # what leaves the system: the selected answer, or the refusal message

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        d["risk_level"] = self.risk_level.value if self.risk_level else None
        return d
