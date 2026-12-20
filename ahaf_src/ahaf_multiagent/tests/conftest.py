import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ahaf import Claim, Document, KnowledgeBase, Request  # noqa: E402


@pytest.fixture
def kb():
    return KnowledgeBase([
        Document("D1", "nist.gov", True, (
            Claim("AI RMF", "functions", "Govern, Map, Measure, Manage"),
            Claim("AI RMF", "release year", "2023"),
            Claim("AI RMF", "publisher", "NIST"),
        )),
        Document("D2", "iso.org", True, (
            Claim("ISO/IEC 42001", "scope", "AI management system"),
        )),
        Document("D9", "random-blog", False, (          # untrusted source, must be dropped in stage 2
            Claim("AI RMF", "release year", "2021"),
        )),
    ])


@pytest.fixture
def req():
    return Request("REQ-1", "What are the AI RMF functions, publisher and release year?",
                   use_case="governance question answering", business_purpose="policy brief")


GOOD = [Claim("AI RMF", "functions", "Govern, Map, Measure, Manage", "D1"),
        Claim("AI RMF", "release year", "2023", "D1"),
        Claim("AI RMF", "publisher", "NIST", "D1")]
WRONG_YEAR = [Claim("AI RMF", "functions", "Govern, Map, Measure, Manage", "D1"),
              Claim("AI RMF", "release year", "2021", "D9"),
              Claim("AI RMF", "publisher", "NIST", "D1")]
INVENTED = [Claim("AI RMF", "functions", "Govern, Map, Measure, Manage", "D1"),
            Claim("AI RMF", "budget", "$5 million", None),
            Claim("AI RMF", "author count", "12", None)]
