"""Typed, validated configuration for import and analysis."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AccountingMode(StrEnum):
    AUTO = "auto"
    SECURITIES = "securities"
    INFERRED_CASH = "inferred_cash"
    CASH_LEDGER = "cash_ledger"


class CostBasisMethod(StrEnum):
    AVERAGE = "average"
    FIFO = "fifo"


class CalendarMode(StrEnum):
    OBSERVED = "observed"
    BUSINESS = "business"


class PriceConflictPolicy(StrEnum):
    LAST = "last"
    FIRST = "first"
    MEAN = "mean"
    EXCLUDE = "exclude"


class RiskFreeMode(StrEnum):
    MATCH_HORIZON = "match_horizon"
    FIXED_MATURITY = "fixed_maturity"


class RiskFreeFallback(StrEnum):
    CARRY_FORWARD = "carry_forward"
    UNAVAILABLE = "unavailable"
    ZERO = "zero"


class TargetPolicy(StrEnum):
    CARRY_FORWARD = "carry_forward"
    EXACT_YEAR = "exact_year"


class SlashDateOrder(StrEnum):
    AUTO = "auto"
    DMY = "dmy"
    MDY = "mdy"


class ReturnFrequency(StrEnum):
    AUTO = "auto"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


PERIODS_PER_YEAR = {
    ReturnFrequency.DAILY: 252,
    ReturnFrequency.WEEKLY: 52,
    ReturnFrequency.MONTHLY: 12,
}

RISK_FREE_MATURITIES: tuple[int, ...] = (1, 3, 5, 10, 20, 30)


class ImportSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    dotted_day_first: bool = True
    slash_date_order: SlashDateOrder = SlashDateOrder.AUTO
    decimal_separator: str = Field(default="auto", pattern=r"^(auto|\.|,)$")
    import_legacy_broker_blocks: bool = True
    price_conflict_policy: PriceConflictPolicy = PriceConflictPolicy.LAST
    weight_sum_tolerance: float = Field(default=0.005, ge=0.0, le=0.1)


class AnalysisSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    accounting_mode: AccountingMode = AccountingMode.AUTO
    cost_basis_method: CostBasisMethod = CostBasisMethod.AVERAGE
    calendar_mode: CalendarMode = CalendarMode.OBSERVED
    max_carry_forward_days: int | None = Field(default=10, ge=0)
    stale_after_days: int = Field(default=5, ge=1)
    use_transaction_prices: bool = True
    valuation_end: date | None = None

    rf_country: str | None = None
    rf_mode: RiskFreeMode = RiskFreeMode.MATCH_HORIZON
    rf_maturity: int = 1
    rf_fallback: RiskFreeFallback = RiskFreeFallback.CARRY_FORWARD

    return_frequency: ReturnFrequency = ReturnFrequency.AUTO
    var_confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    min_observations: int = Field(default=20, ge=2)

    target_policy: TargetPolicy = TargetPolicy.CARRY_FORWARD

    def cache_key(self) -> str:
        return self.model_dump_json()
