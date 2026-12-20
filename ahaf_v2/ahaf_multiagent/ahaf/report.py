"""Outcome reporting for a release gate (recommendation 10).

A residual rate among released answers says nothing about the answers that were withheld, so two gates can only be
compared when every outcome is counted or when they are compared at equal coverage. `outcome_table` reports all five
outcomes per request, and `risk_coverage` the hallucinated share at every coverage of a ranked list of answers.
"""
from __future__ import annotations

import random
from collections import Counter

OUTCOMES = ("correct", "hallucinated", "honest refusal", "false refusal", "nothing")


def outcome_table(rows) -> dict:
    """`rows`: dicts with `answerable` (bool) and `outcome` (one of OUTCOMES)."""
    rows = list(rows)
    bad = {r["outcome"] for r in rows} - set(OUTCOMES)
    if bad:
        raise ValueError(f"unknown outcomes {sorted(bad)}")
    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]

    def share(sub, *names):
        return round(100 * sum(r["outcome"] in names for r in sub) / len(sub) + 1e-9, 1) if sub else None
    released = sum(r["outcome"] in ("correct", "hallucinated") for r in rows)
    halluc = sum(r["outcome"] == "hallucinated" for r in rows)
    return {"requests": n, "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "hallucinated_per_100": share(rows, "hallucinated"),
            "correct_per_100_answerable": share(ans, "correct"),
            "withheld_per_100_answerable": share(ans, "false refusal", "nothing"),
            "safe_per_100_unanswerable": share(una, "honest refusal", "nothing"),
            "coverage_per_100": round(100 * released / n + 1e-9, 1),
            "hallucinated_share_of_released": round(100 * halluc / released + 1e-9, 1) if released else None,
            "utility_per_100": round(100 * (sum(r["outcome"] == "correct" for r in rows) - halluc) / n, 1)}


def risk_coverage(scores, unacceptable) -> dict:
    """Release the lowest-scored answers first. Returns the curve and its mean (AURC, lower is better); answers with
    equal scores enter together."""
    pairs = sorted(zip(scores, unacceptable))
    n, k, curve, i = len(pairs), 0, [], 0
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            k += int(pairs[j][1])
            j += 1
        curve += [{"coverage": j / n, "risk": k / j, "limit": pairs[i][0]}] * (j - i)
        i = j
    return {"curve": curve, "aurc": sum(c["risk"] for c in curve) / n if n else None}


def at_coverage(scores, unacceptable, coverage: float) -> float:
    """Hallucinated share when the `coverage` share of answers with the lowest scores is released."""
    s = sorted(zip(scores, unacceptable))
    k = max(1, round(coverage * len(s)))
    return sum(int(u) for _, u in s[:k]) / k


def paired_bootstrap(a, b, reps: int = 5000, seed: int = 0) -> dict:
    """95% interval of mean(b) - mean(a) per 100 requests for two 0/1 lists over the same requests."""
    if len(a) != len(b):
        raise ValueError("paired lists differ in length")
    rng, n = random.Random(seed), len(a)
    d = [y - x for x, y in zip(a, b)]
    sims = sorted(100 * sum(rng.choices(d, k=n)) / n for _ in range(reps))
    return {"difference_per_100": round(100 * sum(d) / n, 1),
            "ci95": [round(sims[int(0.025 * reps)], 1), round(sims[int(0.975 * reps)], 1)]}
