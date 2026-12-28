"""Turns the master predictor's numbers into an answer a person can use.

The wording follows the evidence, not the other way round: whether a direction
is given, and how the range is described, comes from ``Reading``, and every
answer states how often answers like it were right.
"""

from __future__ import annotations

import datetime as dt
import math
import uuid
from dataclasses import dataclass, field, replace

import pandas as pd
from sqlalchemy.orm import Session

from app.core.calendars import get_calendar
from app.core.coins import is_stablecoin
from app.db.models.enums import AdjustmentBasis
from app.db.models.instrument import Instrument
from app.forecasting.base import ForecastContext
from app.forecasting.master.engine import MASTER, Reading
from app.forecasting.master.fear import as_known, fear_features, fear_index
from app.forecasting.master.features import MIN_BARS
from app.forecasting.master.markets import PROFILES, Drift, Market, market_of
from app.forecasting.master.model import load_weights
from app.forecasting.store import store_forecast
from app.pit.availability import AsOf
from app.services.company import CompanyDates, company_dates
from app.services.conditions import outside_price
from app.services.data_access import SeriesBundle, load_series

# Five years of sessions, which the slowest feature looks back over, and some.
LOOKBACK = dt.timedelta(days=2000)


@dataclass
class HorizonAnswer:
    horizon: str
    bars: int
    target_date: str
    low: float
    high: float
    middle: float
    chance_up: float
    direction: str
    direction_reason: str
    # The range beat a plain estimate both before 2024 and in the exam.
    range_tested: bool
    # Of ranges like this in the exam, the share that held (0.80 is perfect).
    range_held: float
    typical_move: float
    chance_above: float | None
    text: str
    evidence: dict
    # "options market", "results date" or empty: what sharpened the range.
    sharpened_by: str = ""
    forecast_id: uuid.UUID | None = None


@dataclass
class Prediction:
    instrument: Instrument
    market: Market
    price: float
    price_date: str
    currency: str
    horizons: list[HorizonAnswer]
    summary: str
    warnings: list[str] = field(default_factory=list)
    dates: CompanyDates = field(default_factory=CompanyDates)


def context_for(series: SeriesBundle) -> ForecastContext:
    """Prices and the market they came from: all a replay over the past may use."""
    market = market_of(series.instrument.instrument_type, series.instrument.symbol)
    return ForecastContext(
        timestamps=tuple(series.timestamps),
        close=tuple(series.close),
        high=tuple(series.high),
        low=tuple(series.low),
        volume=tuple(series.volume),
        # The last observation, not "now": a model must not be credited with
        # seeing a session that has not closed.
        information_cutoff=series.timestamps[-1],
        trading_days_per_year=PROFILES[market].bars_per_year,
        extras={"market": market},
    )


def with_conditions(
    session: Session, series: SeriesBundle, context: ForecastContext
) -> tuple[ForecastContext, CompanyDates]:
    """Add what else was known at the last price: fear, and the next results.

    Only for a forecast made at that price. Handed to a replay, today's fear
    would leak into every earlier day.
    """
    instrument, market = series.instrument, context.extras["market"]
    calendar = get_calendar(instrument.calendar_code)
    extras, dates = dict(context.extras), CompanyDates()
    index = fear_index(market, instrument.symbol, series.currency)
    if index:
        values = outside_price(session, index, Market.INDEX, series.as_of)
        # European fixings happen before the US close the index is taken at.
        day = pd.Timestamp(series.timestamps[-1].astimezone(calendar.tz).date(), tz="UTC")
        day -= pd.Timedelta(days=int(market is Market.FOREX))
        if len(values):
            values.index = pd.DatetimeIndex(values.index).tz_convert("UTC").normalize()
            row = as_known(fear_features(values), pd.DatetimeIndex([day])).iloc[0]
            if row.notna().all():
                extras["fear"] = {name: float(v) for name, v in row.items()}
    if market is Market.STOCK:
        dates = company_dates(session, instrument, series.as_of, series.timestamps, series.close)
        if dates.outlook:
            extras["reports"] = dates.outlook
    return replace(context, extras=extras), dates


def _target_date(instrument: Instrument, last: dt.datetime, bars: int) -> dt.date:
    calendar = get_calendar(instrument.calendar_code)
    day = last.astimezone(calendar.tz).date()
    while bars:
        day += dt.timedelta(days=1)
        bars -= calendar.is_trading_day(day)
    return day


def _money(value: float) -> str:
    """Enough digits to be useful: 48,376 and 1.0677 and 0.00001234."""
    digits = max(0, min(8, 4 - math.floor(math.log10(value)))) if value > 0 else 2
    return f"{value:,.{digits}f}"


def _day(day: dt.date) -> str:
    return f"{day.day} {day:%b %Y}"


def _why(reading: Reading) -> str:
    exam = reading.plain_record["exam"]
    if reading.direction_earned:
        if reading.call == "none":
            return "The pull back towards normal is too weak today to call a direction."
        return (
            "These indices tend to be pulled back towards normal. Calls like this were right "
            f"{exam['direction_hit_rate']:.0%} of the time in the 2024-2026 test "
            f"({exam['direction_calls']} calls)."
        )
    if reading.fit.drift == Drift.EQUITY_PREMIUM:
        return (
            "No call. The odds include the small long-run reward for holding shares, "
            "but that did not hold up well enough in testing to count as a signal."
        )
    if reading.fit.drift == Drift.MEAN_REVERSION:
        return "No call. The pull back towards normal did not pass both tests at this horizon."
    return "No call. Nothing tested could reliably tell up from down in this market."


def _answer(
    reading: Reading,
    horizon: str,
    price: float,
    target: dt.date,
    above: float | None,
    results_on: dt.date | None,
) -> HorizonAnswer:
    q = reading.quantiles()
    low, middle, high = (price * math.exp(q[level]) for level in (0.10, 0.50, 0.90))
    held = reading.held
    chance_above = reading.chance_above(math.log(above / price)) if above else None
    text = (
        f"By {_day(target)}: between {_money(low)} and {_money(high)}, 8 times in 10 "
        f"(ranges like this held {held:.0%} of the time in the 2024-2026 test). "
    )
    if reading.report_inside and results_on:
        text += f"Results are due {_day(results_on)}. "
        if reading.wider_sigma is None or reading.wider_record is None:
            text += "The range is wider than usual because of that. "
        else:
            wide = reading.wider_sigma / reading.sigma
            exam = reading.wider_record["exam"]
            lower, upper = (
                _money(price * math.exp(q[0.50] + (q[level] - q[0.50]) * wide))
                for level in (0.10, 0.90)
            )
            text += (
                f"With results due, {lower} to {upper} is the safer range: in "
                f"{exam['report_windows']} test cases ranges like that held "
                f"{exam['report_inside_80']:.0%} of the time, ordinary ones "
                f"{exam['report_inside_80_before']:.0%}. "
            )
    if not reading.range_earned:
        text += "This far ahead the range is no sharper than a plain estimate. "
    if reading.call == "none":
        text += f"No call on direction; the odds of a rise are {reading.chance_up:.0%}."
    else:
        text += f"More likely {reading.call}: the odds of a rise are {reading.chance_up:.0%}."
    if above and chance_above is not None:
        # The fitted shape stops at 1 in 100 either side.
        odds = (
            "1% or less" if chance_above <= 0.01
            else "99% or more" if chance_above >= 0.99
            else f"{chance_above:.0%}"
        )
        text += f" Chance of ending above {_money(above)}: {odds}."
    return HorizonAnswer(
        horizon=horizon,
        bars=reading.fit.bars,
        target_date=target.isoformat(),
        low=low,
        high=high,
        middle=middle,
        chance_up=reading.chance_up,
        direction=reading.call,
        direction_reason=_why(reading),
        range_tested=reading.range_earned,
        range_held=held,
        typical_move=reading.sigma * reading.fit.spread,
        chance_above=chance_above,
        text=text,
        evidence=reading.record,
        sharpened_by={"fear": "options market", "reports": "results date"}.get(
            reading.upgrade, ""
        ),
    )


def predict(
    session: Session,
    instrument: Instrument,
    *,
    as_of: AsOf,
    above: float | None = None,
    store: bool = False,
) -> Prediction:
    """Every horizon the predictor supports, for one instrument.

    With ``store`` each forecast is saved unchangeably and scored once its
    horizon closes, which builds a live record beside the tested one.
    """
    series = load_series(
        session,
        instrument,
        as_of=as_of,
        start=as_of.cutoff - LOOKBACK,
        end=as_of.cutoff,
        adjustment_basis=AdjustmentBasis.TOTAL_RETURN,
        min_bars=MIN_BARS,
    )
    context, dates = with_conditions(session, series, context_for(series))
    market = context.extras["market"]
    price, last = series.close[-1], series.timestamps[-1]

    answers = []
    for horizon in MASTER.spec.supported_horizons:
        reading = MASTER.read(context, horizon)
        target = _target_date(instrument, last, reading.fit.bars)
        answer = _answer(reading, horizon, price, target, above, dates.next_day)
        if store:
            answer.forecast_id = store_forecast(
                session,
                instrument_id=instrument.id,
                model=MASTER,
                context=context,
                distribution=MASTER.forecast(context, horizon),
            ).id
        answers.append(answer)

    warnings = []
    price_date = last.astimezone(get_calendar(instrument.calendar_code).tz).date()
    age = (as_of.cutoff - last).days
    if age > 5:
        warnings.append(
            f"The newest price is {age} days old ({_day(price_date)}); the ranges start from it."
        )
    fitted_through = load_weights()["data_through"]
    if last.date().isoformat() < load_weights()["exam_start"]:
        warnings.append(
            "This looks at the past with a predictor fitted on data up to "
            f"{fitted_through}, so it is a replay, not a fair test."
        )
    if is_stablecoin(instrument.symbol):
        warnings.append(
            "Its issuer promises to hold this coin at one dollar. The range shows its ordinary "
            "wobble; it cannot show the promise being broken, which is the real risk. The test "
            "results quoted come from ordinary coins."
        )
    if market is Market.OTHER:
        warnings.append("This kind of market was not in the training data.")
    if any(g["expected_sessions"] > 5 for g in series.gaps):
        warnings.append("Several trading days are missing from this price history.")

    if dates.outlook and dates.outlook.announced_in is None:
        chance = dates.outlook.history.expected(len(series) - 1, 5)
        if chance >= 0.25:
            warnings.append(
                f"No results date has been announced. Going by past years, the odds of results "
                f"within a week are {chance:.0%}, and the ranges do not allow for that."
            )

    calls = [a for a in answers if a.direction != "none"]
    lead = (
        f"{instrument.symbol}: held at one dollar by its issuer, last seen at {price:.4f}."
        if is_stablecoin(instrument.symbol)
        else f"{instrument.symbol}: leaning {calls[0].direction}."
        if len({a.direction for a in calls}) == 1
        else f"{instrument.symbol}: mixed, depending on how far ahead you look."
        if calls
        else f"{instrument.symbol}: no reliable call on direction, but a range you can plan around."
    )
    week = next(a for a in answers if a.horizon == "5d")
    return Prediction(
        instrument=instrument,
        market=market,
        price=price,
        price_date=price_date.isoformat(),
        currency=series.currency,
        horizons=answers,
        summary=f"{lead} {week.text}",
        warnings=warnings,
        dates=dates,
    )
