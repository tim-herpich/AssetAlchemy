import pandas as pd
import pytest
from conftest import rf_table

from assetalchemy.core.riskfree import RiskFreeProvider
from assetalchemy.data.loader import load_frames
from assetalchemy.core.models import Dataset
from assetalchemy.settings import AnalysisSettings, RiskFreeFallback, RiskFreeMode

RF = rf_table([
    (2023, "Germany", 0.02585, 0.02585, 0.02563, 0.02560, 0.02557, 0.02452),
    (2024, "Germany", 0.03194, 0.02324, 0.01949, 0.02031, 0.02031, 0.02279),
    (2025, "Germany", 0.02249, 0.02019, 0.02157, 0.02362, 0.02477, 0.02592),
    (2024, "France", 0.03, 0.03, 0.03, 0.03, 0.03, 0.03),
    (2020, "Germany", -0.0065, -0.007, -0.0068, -0.005, -0.0025, -0.001),
])


def _provider(**kw) -> RiskFreeProvider:
    table = load_frames({Dataset.RISK_FREE: RF}).risk_free
    return RiskFreeProvider(table, AnalysisSettings(**kw))


def test_horizon_matched_maturity_never_reuses_three_year_for_five():
    p = _provider()
    assert p.maturity_for(5) == 5
    assert p.maturity_for(3) == 3
    assert p.maturity_for(1) == 1 and p.maturity_for(0.25) == 1
    assert p.maturity_for(2) == 1  # tie -> shorter
    assert p.maturity_for(7) == 5 and p.maturity_for(15) == 10
    fixed = _provider(rf_mode=RiskFreeMode.FIXED_MATURITY, rf_maturity=10)
    assert fixed.maturity_for(5) == 10


def test_decimal_interpretation_and_negative_yields():
    p = _provider()
    assert p.quote(2023, 1).value == pytest.approx(0.02585)
    assert p.quote(2020, 5).value == pytest.approx(-0.0068)
    assert p.per_period(-0.0068, 252) == pytest.approx((1 - 0.0068) ** (1 / 252) - 1)
    assert p.per_period(0.02585, 252) * 252 == pytest.approx(0.02553, abs=1e-4)


def test_missing_year_fallbacks_are_explicit():
    carry = _provider()
    q = carry.quote(2026, 5)
    assert q.source == "carried" and q.source_year == 2025 and q.value == pytest.approx(0.02157)
    gap = carry.quote(2022, 1)
    assert gap.source == "carried" and gap.source_year == 2020
    assert carry.quote(2019, 1).source == "unavailable"  # never carried backwards (no look-ahead)
    assert _provider(rf_fallback=RiskFreeFallback.UNAVAILABLE).quote(2026, 5).value is None
    zero = _provider(rf_fallback=RiskFreeFallback.ZERO).quote(2026, 5)
    assert zero.value == 0.0 and zero.source == "zero"
    assert any("carried forward" in n for n in carry.disclosures())


def test_country_selection():
    assert _provider().country == "Germany"
    assert _provider(rf_country="France").country == "France"
    assert _provider(rf_country="Atlantis").country == "Germany"


def test_series_by_year_and_window():
    p = _provider(rf_mode=RiskFreeMode.FIXED_MATURITY, rf_maturity=1)
    dates = pd.to_datetime(["2023-12-29", "2024-01-02"])
    s, quotes = p.series(dates, 252)
    assert s.iloc[0] == pytest.approx(p.per_period(0.02585, 252))
    assert s.iloc[1] == pytest.approx(p.per_period(0.03194, 252))
    m = _provider()
    s2, q2 = m.series(dates, 252, horizon_years=3, window_start=pd.Timestamp("2023-01-01"))
    assert (s2 == m.per_period(0.02585, 252)).all() and q2[0].maturity == 3
    none, _ = _provider(rf_fallback=RiskFreeFallback.UNAVAILABLE).series(pd.to_datetime(["2030-01-02"]), 252)
    assert none is None
