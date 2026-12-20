"""Turn rows of the Kaggle 'LLM RAG Hallucination Dataset' (datascikhan/llm-rag-hallucination-and-faithfulness-
benchmark) into AHAF objects: the Provided_Context becomes a grounded document of atomic facts, and the
LLM_Generated_Response becomes a list of atomic claims.

Both parsers are rule-based and written for this dataset's templated text. They are adapters, not general claim
extractors; with free-form LLM output an NLI- or LLM-based claim extractor would take their place.
"""
from __future__ import annotations

import re

from ahaf import Claim, Document

CTX = re.compile(
    r"(?P<org>[A-Z][\w&.'-]*(?: [A-Z][\w&.'-]*)*) is an? (?P<sector>[\w &-]+?) company founded in (?P<founded>\d{4})\. "
    r"It is headquartered in (?P<hq>[^.]+?)\. The company reported revenue of \$(?P<rev25>[\d,]+) in 2025, up from "
    r"\$(?P<rev24>[\d,]+) in 2024\. (?P=org) employs approximately (?P<emp>\d+) people and specializes in "
    r"(?P<tech>[^.]+?)\. The company's flagship product is (?P<product>[^,]+?), with a growth rate of "
    r"(?P<growth>-?[\d.]+)% and a performance metric of (?P<perf>[\d.]+)\.")


def money(s: str) -> str:
    return str(int(s.replace(",", "").replace("$", "")))


def num(s: str) -> str:
    """Canonical number text: '17.30%' -> '17.3', '0.80' -> '0.8', '0500' -> '500'."""
    s = s.strip().rstrip("%").rstrip(".").replace(",", "")
    v = float(s)
    return str(int(v)) if v == int(v) else repr(round(v, 6)).rstrip("0").rstrip(".")


def parse_context(ctx: str, doc_id: str) -> tuple[list[str], Document]:
    """Return organization names and one Document holding their atomic facts."""
    facts, orgs = [], []
    for m in CTX.finditer(ctx):
        o = m["org"]
        orgs.append(o)
        facts += [
            Claim(o, "sector", m["sector"]), Claim(o, "founded", m["founded"]),
            Claim(o, "headquarters", m["hq"]), Claim(o, "headquarters", m["hq"].split(",")[0]),   # city alone
            Claim(o, "revenue 2025", money(m["rev25"])), Claim(o, "revenue 2024", money(m["rev24"])),
            Claim(o, "revenue", money(m["rev25"])), Claim(o, "revenue", money(m["rev24"])),   # year not stated
            Claim(o, "employees", num(m["emp"])), Claim(o, "technology", m["tech"]),
            Claim(o, "product", m["product"]), Claim(o, "growth rate", num(m["growth"])),
            Claim(o, "performance metric", num(m["perf"])),
        ]
    if not orgs:
        raise ValueError(f"context not in the expected template: {ctx[:80]}")
    return orgs, Document(doc_id, "provided-context", True, tuple(facts))


# (pattern, attribute, value-normaliser). The subject is the organization named in the response, else the
# first organization of the context ("the company", "the organization").
MONEY = r"\$(?P<v>[\d,]+)"
NUM = r"(?P<v>-?[\d,]*\.?\d+%?)"
CLAIM_PATTERNS = [
    (re.compile(r"reported revenue of " + MONEY + r" in (?P<y>20\d\d)"), "revenue {y}", money),
    (re.compile(r"reported " + MONEY + r" in revenue for (?P<y>20\d\d)"), "revenue {y}", money),
    (re.compile(r"generated " + MONEY + r" in revenue in (?P<y>20\d\d)"), "revenue {y}", money),
    (re.compile(r"generated " + MONEY + r" in revenue"), "revenue", money),
    (re.compile(r"(?:has|with) revenue of " + MONEY), "revenue", money),
    (re.compile(r"the revenue was " + MONEY), "revenue", money),
    (re.compile(r"(?:has|only has about|and) " + NUM + r" employees"), "employees", num),
    (re.compile(r"employs approximately " + NUM + r" people"), "employees", num),
    (re.compile(r"founded in (?P<v>\d{4})", re.I), "founded", str),
    (re.compile(r"growth rate (?:is|of)(?: actually)? " + NUM), "growth rate", num),
    (re.compile(r"performance metric (?:is|of)(?: actually)? " + NUM), "performance metric", num),
    (re.compile(r"uses (?P<v>[^.,]+?) as its primary technology"), "technology", str),
    (re.compile(r"primary technology is (?P<v>[^.,]+?)(?:,|\.|$| not)"), "technology", str),
    (re.compile(r"(?:specializes in|uses) (?P<v>[^.,]+?)\.?$"), "technology*", str),   # only if no other technology claim
    (re.compile(r"operates in the (?P<v>[\w &-]+?) sector"), "sector", str),
    (re.compile(r"headquartered in (?P<v>[^.]+?)(?:\.|$| not)"), "headquarters", str),
    (re.compile(r"headquarters is in (?P<v>[^,.]+?)(?:,|\.|$)"), "headquarters", str),
    (re.compile(r"(?:flagship|primary|main) product is (?P<v>[^,.]+?)(?:,|\.|$| not)"), "product", str),
]
KEY_FACTS = re.compile(r"[Ff]ounded in (?P<y>\d{4}),? (?P<e>-?[\d,]+) employees")


def extract_claims(resp: str, orgs: list[str], doc_id: str) -> list[Claim]:
    subject = next((o for o in orgs if o in resp), orgs[0])
    claims: list[Claim] = []
    seen = set()

    def add(attr, value):
        k = (attr, value)
        if k not in seen:
            seen.add(k)
            claims.append(Claim(subject, attr, value, doc_id))

    m = KEY_FACTS.search(resp)
    if m:
        add("employees", num(m["e"]))
    for pat, attr, norm in CLAIM_PATTERNS:
        if attr == "technology*":
            if any(c.attribute == "technology" for c in claims):
                continue
            attr = "technology"
        for m in pat.finditer(resp):
            a = attr.format(**{k: v for k, v in m.groupdict().items() if k != "v"})
            try:
                add(a, norm(m["v"]))
            except ValueError:
                add(a, m["v"])
    # "revenue 2025" also implies an undated revenue claim; keep the dated one only
    return claims
