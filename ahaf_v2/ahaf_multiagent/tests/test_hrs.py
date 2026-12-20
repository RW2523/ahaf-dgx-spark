"""Eq. (8) and Table VI."""
import itertools

import pytest

from ahaf import HRSComponents, RiskLevel, hrs, risk_level


def test_eq8_weights():
    assert hrs(HRSComponents(G=100, F=0, Q=0, C=0)) == 40.0
    assert hrs(HRSComponents(G=0, F=100, Q=0, C=0)) == 30.0
    assert hrs(HRSComponents(G=0, F=0, Q=100, C=0)) == 20.0
    assert hrs(HRSComponents(G=0, F=0, Q=0, C=100)) == 10.0
    assert hrs(HRSComponents(G=50, F=20, Q=10, C=40)) == pytest.approx(0.4 * 50 + 0.3 * 20 + 0.2 * 10 + 0.1 * 40)


def test_weights_must_sum_to_one_and_components_in_range():
    with pytest.raises(ValueError):
        hrs(HRSComponents(10, 10, 10, 10), {"G": 0.5, "F": 0.3, "Q": 0.2, "C": 0.1})
    with pytest.raises(ValueError):
        hrs(HRSComponents(G=120, F=0, Q=0, C=0))


@pytest.mark.parametrize("score,level", [
    (0, RiskLevel.LOW), (20, RiskLevel.LOW), (20.01, RiskLevel.MODERATE), (40, RiskLevel.MODERATE),
    (41, RiskLevel.HIGH), (60, RiskLevel.HIGH), (61, RiskLevel.CRITICAL), (80, RiskLevel.CRITICAL),
    (81, RiskLevel.UNACCEPTABLE), (100, RiskLevel.UNACCEPTABLE)])
def test_table_vi_bands(score, level):
    assert risk_level(score) is level


def test_claim_level_hrs_cannot_exceed_70():
    """With claim-level G and F (Section V-E-1) the shares of NO COVERAGE and CONTRADICT claims sum to at
    most 100%, so 0.4G + 0.3F <= 40 and HRS <= 40 + 20 + 10 = 70: the Unacceptable band is unreachable
    unless F comes from the response-level detector fallback."""
    worst = 0.0
    n = 10
    for no_cov, contra in itertools.product(range(n + 1), repeat=2):
        if no_cov + contra > n:
            continue
        G, F = 100 * no_cov / n, 100 * contra / n
        worst = max(worst, hrs(HRSComponents(G=G, F=F, Q=100, C=100)))
    assert worst == pytest.approx(70.0)
    assert risk_level(worst) is RiskLevel.CRITICAL
