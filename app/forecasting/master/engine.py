"""The master predictor as a registered model.

It starts from the price alone. Two things known beforehand can sharpen that,
each only where it proved itself against the plain range: how much the options
market is charging for protection, and an announced earnings day.

Every fitted number comes from ``weights.json``, and beside each sits the
record that number earned: walk-forward before 2024, then one exam on
2024-2026. :func:`earned` turns that record into permission. A skill that did
not clear both tests is never presented as one, whatever today's number says.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.errors import InsufficientDataError
from app.db.models.enums import ForecastTarget
from app.forecasting.base import (
    DEFAULT_QUANTILES,
    ForecastContext,
    ForecastDistribution,
    Forecaster,
    ModelSpec,
    register_model,
)
from app.forecasting.master.fear import FEAR_FEATURES
from app.forecasting.master.features import MIN_BARS, compute
from app.forecasting.master.markets import PROFILES, Drift, Market
from app.forecasting.master.model import Fit, load_weights
from app.forecasting.master.reports import ReportOutlook, widen

MODEL_KEY = "master"
# Below this the odds are too close to even to be called a direction. The hit
# rates in the record count exactly the forecasts beyond it.
CALL_MARGIN = 0.05
_MIN_T = 2.0


# Skill -> its improvement and its t-statistic in the record.
_RECORD_KEYS = {
    "skill": ("skill", "skill_t"),
    "direction": ("direction_skill", "direction_t"),
    # An upgrade's improvement on the plain predictor.
    "sharper": ("sharper", "sharper_t"),
}


def earned(record: dict, skill: str) -> bool:
    """Whether ``skill`` was real before 2024 *and* again in the exam."""
    gain, t = _RECORD_KEYS[skill]
    return all(
        record[part][gain] > 0 and record[part][t] >= _MIN_T for part in ("before", "exam")
    )


@dataclass(frozen=True, slots=True)
class Reading:
    """One market, one horizon, one price history: the forecast before wording."""

    market: Market
    fit: Fit
    record: dict
    centre: float
    sigma: float
    # The record of the plain predictor: direction never comes from an upgrade.
    plain_record: dict
    # What sharpened the range: "fear", "reports", or nothing.
    upgrade: str = ""
    # An announced report falls inside the horizon.
    report_inside: bool = False
    # With a report inside but the adjustment unearned at this horizon: the
    # range it would have given, and the record behind it.
    wider_sigma: float | None = None
    wider_record: dict | None = None

    @property
    def range_earned(self) -> bool:
        return earned(self.record, "skill")

    @property
    def held(self) -> float:
        """Share of 80% ranges like this one that held in the exam."""
        exam = self.record["exam"]
        if self.upgrade == "reports" and self.report_inside:
            return exam["report_inside_80"]
        return exam["inside_80"]

    @property
    def direction_earned(self) -> bool:
        return self.fit.drift != Drift.NONE and earned(self.plain_record, "direction")

    @property
    def chance_up(self) -> float:
        return self.chance_above(0.0)

    @property
    def call(self) -> str:
        """``up``, ``down`` or ``none``."""
        lean = self.chance_up - 0.5
        if not self.direction_earned or abs(lean) < CALL_MARGIN:
            return "none"
        return "up" if lean > 0 else "down"

    def quantiles(self, levels: tuple[float, ...] = DEFAULT_QUANTILES) -> dict[float, float]:
        values = self.fit.quantiles(
            np.array([self.centre]), np.array([self.sigma]), np.asarray(levels)
        )[0]
        return {q: float(v) for q, v in zip(levels, values, strict=True)}

    def chance_above(self, log_return: float) -> float:
        # Rounded so the ends of the fitted shape read as 0.01 and 0.99 exactly.
        return round(1.0 - self.fit.cdf(self.centre, self.sigma, log_return), 6)


class MasterForecaster(Forecaster):
    spec = ModelSpec(
        key=MODEL_KEY,
        version="1.1.0",
        family="multi_market",
        display_name="Master predictor",
        description=(
            "One predictor for stocks, indices, crypto, currencies, commodities and "
            "volatility indices. Predicts the range from how the price has been moving, "
            "and a direction only in markets where that survived testing."
        ),
        target=ForecastTarget.LOG_RETURN,
        supported_horizons=("1d", "5d", "1mo", "3mo"),
        min_observations=MIN_BARS,
        limitations=(
            "It predicts how far a price may move much better than which way.",
            "It reads prices, announced earnings dates and, for indices a day ahead, the "
            "options market. News and economic data were tested and did not help.",
            "Its weights were fitted on history up to their data date, so replaying it on "
            "earlier prices is not an out-of-sample test. The exam record is.",
            "Tested on daily closes, before any trading cost.",
        ),
        invalidation_conditions=(
            "An event it was not told about, such as an unscheduled announcement.",
            "A trading halt, delisting, currency peg break or redenomination.",
        ),
        assumptions=(
            "Recent movement carries information about coming movement.",
            "Outcomes, measured against the predicted range, keep the shape they had in training.",
        ),
        hyperparameters={"weights": "app/forecasting/master/weights.json"},
    )

    def read(self, context: ForecastContext, horizon: str) -> Reading:
        self.check_context(context, horizon)
        market = Market(context.extras.get("market", Market.OTHER))
        entry = load_weights()["markets"][market][horizon]
        fit = Fit.from_dict(entry["fit"])
        # A source with one price a day repeats it as high and low. That is a
        # missing range, not a day without movement.
        ranged = len(context.high) == len(context.close) == len(context.low) and any(
            h > lo for h, lo in zip(context.high[-21:], context.low[-21:], strict=True)
        )
        prices: list = [np.asarray(context.close, dtype=float)]
        if ranged:
            prices += [np.asarray(context.high, dtype=float), np.asarray(context.low, dtype=float)]
        row = compute(*prices).iloc[-1:]

        record = entry["evidence"]
        extra: dict = {}
        fear = context.extras.get("fear")
        if fear and "fear" in entry and earned(entry["fear"]["evidence"], "sharper"):
            fit = Fit.from_dict(entry["fear"]["fit"])
            record = entry["fear"]["evidence"]
            row = row.assign(**{name: fear[name] for name in FEAR_FEATURES})
            extra["upgrade"] = "fear"
        sigma = float(fit.sigma(row)[0])
        if not (row["base"].iloc[0] > 0 and math.isfinite(sigma)):
            raise InsufficientDataError(
                "the price has barely moved in the past year, so there is no usual "
                "movement to measure a forecast against",
                details={"model": self.spec.key},
            )

        outlook: ReportOutlook | None = context.extras.get("reports")
        tested = load_weights().get("reports", {}).get(horizon, {}).get("announced")
        if market is Market.STOCK and ranged and outlook and outlook.announced_in and tested:
            inside = outlook.announced_in <= fit.bars
            allowed = self._with_report(prices, outlook, fit, float(inside))
            if earned(tested, "sharper"):
                sigma, record = allowed, tested
                extra = {"upgrade": "reports", "report_inside": inside}
            elif inside:
                extra |= {
                    "report_inside": True, "wider_sigma": allowed, "wider_record": tested,
                }
        centre = float(fit.centre(row, np.array([sigma]))[0])
        return Reading(market, fit, record, centre, sigma, entry["evidence"], **extra)

    @staticmethod
    def _with_report(
        prices: list[np.ndarray], outlook: ReportOutlook, fit: Fit, reports: float
    ) -> float:
        """The range when ``reports`` earnings days fall inside the horizon."""
        close, high, low = prices
        ordinary: pd.DataFrame = compute(*outlook.history.ordinary(high, low, close)).iloc[-1:]
        k = outlook.history.multiplier(len(close) - 1)
        return float(
            widen(fit.sigma(ordinary), fit.bars, np.array([reports]), np.array([k]))[0]
        )

    def forecast(self, context: ForecastContext, horizon: str) -> ForecastDistribution:
        reading = self.read(context, horizon)
        quantiles = reading.quantiles()
        profile = PROFILES[reading.market]
        spread = reading.sigma * reading.fit.spread
        warnings = []
        if not reading.range_earned:
            warnings.append(
                f"At this horizon the range for {profile.display_name.lower()} did not beat a "
                "plain one-year volatility estimate in both tests."
            )
        if reading.wider_sigma is not None:
            warnings.append(
                "Results are due inside this horizon and the range does not allow for them."
            )
        if reading.fit.drift != Drift.NONE and not reading.direction_earned:
            warnings.append("The lean in the central estimate did not pass both tests.")
        out = ForecastDistribution(
            target=ForecastTarget.LOG_RETURN,
            horizon_label=horizon,
            horizon_bars=reading.fit.bars,
            point_estimate=quantiles[0.50],
            quantiles=quantiles,
            predicted_volatility=spread * math.sqrt(profile.bars_per_year / reading.fit.bars),
            prob_positive=reading.chance_up,
            distribution_family="empirical",
            distribution_params={"centre": reading.centre, "sigma": reading.sigma},
            contributing_factors=[
                {"factor": "market", "value": str(reading.market)},
                {"factor": "expected_move", "value": spread},
                {"factor": "centre", "value": reading.centre, "basis": str(reading.fit.drift)},
                # Enough to repeat the forecast: these are not in the price history.
                {"factor": "upgrade", "value": reading.upgrade or "none",
                 "fear": context.extras.get("fear"),
                 "report_in_sessions": getattr(
                     context.extras.get("reports"), "announced_in", None
                 )},
            ],
            observations_used=len(context),
            warnings=warnings,
        )
        out.validate()
        return out


MASTER = MasterForecaster()
register_model(MASTER)
