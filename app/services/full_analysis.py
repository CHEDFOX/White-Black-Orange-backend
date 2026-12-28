"""Everything the platform can say about one market, in one answer.

It gathers, in this order: the forecast, what the price has been doing, the
crowd, what the market depends on, the company behind it, the news and the
dates ahead. Each finding says which way it leans and whether it was *tested*,
meaning it improved forecasts on data it had not seen. Most were not, or failed,
and are there to explain. They are never added up into a call: the forecast is
the forecast, and direction is only ever given by the part that earned it.

Every part can fail on its own. A source that is down, a method short of data
or a key that is not set costs its own paragraph and is listed in ``missing``.
"""

from __future__ import annotations

import datetime as dt
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.coins import is_stablecoin
from app.core.logging import get_logger
from app.core.timeutil import now_utc
from app.db.models.instrument import Instrument
from app.forecasting.master.fear import fear_index
from app.forecasting.master.markets import Market, market_of
from app.ingestion.sources import get_data_source
from app.pit.availability import AsOf
from app.providers.eodhd import DEMO_SYMBOLS
from app.providers.registry import active_provider_keys, get_provider
from app.research.calendars import Event, scheduled
from app.research.sources import Question, question_for
from app.services.analysis_service import (
    FUNDAMENTAL_METHODS,
    PAST_METHODS,
    PRESENT_METHODS,
    RISK_METHODS,
    STATISTICAL_METHODS,
    AnalysisBundle,
    MethodOutcome,
    analyse,
    run_methods,
)
from app.services.company import refresh_company
from app.services.conditions import (
    drivers_for,
    gauge_days,
    gauges_for,
    on_days,
    outside_price,
    own_volatility_index,
    provider_for,
    published,
    refresh_price,
    refresh_series,
)
from app.services.data_access import SeriesBundle, load_series
from app.services.onboarding import candidates
from app.services.prediction_service import LOOKBACK, Prediction, predict
from app.services.research_service import LOOK_BACK, Research, digest, look_up

log = get_logger(__name__)

AHEAD = dt.timedelta(days=45)


@dataclass
class Point:
    """One finding, in a sentence."""

    area: str  # price | crowd | drivers | company | news
    # up | down | caution | none: what people usually take it to mean.
    leans: str
    text: str
    # It improved forecasts on unseen data. False for everything that explains.
    tested: bool = False


@dataclass
class FullAnalysis:
    prediction: Prediction
    mood: MethodOutcome | None
    drivers: MethodOutcome | None
    research: Research | None
    events: list[Event]
    methods: AnalysisBundle
    points: list[Point] = field(default_factory=list)
    watch: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    summary: str = ""


# --- gathering ----------------------------------------------------------------


def eodhd_symbol(session: Session, instrument: Instrument, market: Market) -> str:
    """What EODHD calls an instrument; empty when our key cannot ask about it."""
    source = get_data_source(session, "eodhd")
    if source is None or "eodhd" not in active_provider_keys():
        return ""
    known = [i.identifier for i in instrument.identifiers if i.data_source_id == source.id]
    asks = candidates(instrument.symbol, None if market is Market.OTHER else market)[1]
    symbol = (known or [s for key, s in asks if key == "eodhd"] or [""])[0]
    demo = getattr(get_provider("eodhd"), "is_demo", False)
    return "" if demo and symbol not in DEMO_SYMBOLS else symbol


def question(
    session: Session, instrument: Instrument, market: Market, currency: str
) -> Question:
    country = instrument.country or ("IN" if currency.upper() == "INR" else None)
    asked = question_for(
        market, instrument.symbol, instrument.name, now_utc() - LOOK_BACK, country=country
    )
    return replace(
        asked,
        # Whole hours, so that a repeated question finds the held answer.
        since=asked.since.replace(minute=0, second=0, microsecond=0),
        eodhd_symbol=eodhd_symbol(session, instrument, market),
    )


def refresh_for_forecast(
    session: Session, instrument: Instrument, market: Market, currency: str
) -> list[str]:
    """Only what the forecast itself reads: the fear index and the results dates."""
    notes = []
    index = fear_index(market, instrument.symbol, currency)
    if index and (note := refresh_price(session, index, Market.INDEX)):
        notes.append(note)
    if market is Market.STOCK:
        notes += refresh_company(session, instrument, eodhd_symbol(session, instrument, market))
    return notes


def refresh(session: Session, instrument: Instrument, market: Market, currency: str) -> list[str]:
    """Fetch whatever this instrument's analysis needs; notes on what could not be had."""
    notes = refresh_for_forecast(session, instrument, market, currency)
    drivers = drivers_for(market, instrument.symbol, currency)
    prices = {d.code: d.market for d in drivers if d.market}
    series = [d.code for d in drivers if not d.market]
    for code, _ in gauges_for(market, instrument.symbol, currency).values():
        if provider_for(code):
            series.append(code)
        else:
            prices[code] = Market.INDEX
    for code, kind in prices.items():
        assert kind is not None
        if note := refresh_price(session, code, kind):
            notes.append(note)
    notes += refresh_series(session, series)
    return notes


def refresh_nightly(session: Session) -> list[str]:
    """Bring the surroundings of every market up to date, so that no question waits for them.

    Covers the usual markets even before anybody has asked about one, and the
    gauges that take a request per day of history.
    """
    asked = {
        (market_of(i.instrument_type, i.symbol), i.symbol, i.currency)
        for i in session.execute(select(Instrument)).scalars()
    } | {
        (Market.INDEX, "SPX", "USD"), (Market.CRYPTO, "BTC-USD", "USD"),
        (Market.CRYPTO, "ETH-USD", "USD"), (Market.FOREX, "EURUSD", "USD"),
        (Market.COMMODITY, "XAUUSD", "USD"), (Market.COMMODITY, "WTI", "USD"),
    }
    prices: dict[str, Market] = {}
    series: dict[str, None] = {}
    for market, symbol, currency in sorted(asked):
        for driver in drivers_for(market, symbol, currency):
            if driver.market:
                prices[driver.code] = driver.market
            else:
                series[driver.code] = None
        for code, _ in gauges_for(market, symbol, currency).values():
            if provider_for(code):
                series[code] = None
            else:
                prices[code] = Market.INDEX
    notes = [n for code, kind in prices.items() if (n := refresh_price(session, code, kind))]
    return notes + refresh_series(session, series, backfill=True)


# --- the crowd and the drivers ------------------------------------------------


def _bar_days(series: SeriesBundle) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(series.timestamps).tz_convert("UTC").normalize()


def crowd(session: Session, series: SeriesBundle, market: Market) -> MethodOutcome | None:
    """Mood and behaviour; None for a volatility index, which *is* a mood, and for a
    coin held at a dollar, which has none."""
    if market is Market.VOLATILITY or is_stablecoin(series.instrument.symbol):
        return None
    instrument, days = series.instrument, _bar_days(series)
    given = {}
    gauges = gauges_for(market, instrument.symbol, series.currency)
    for name, (code, sign) in gauges.items():
        if provider_for(code):
            values = published(session, code, series.as_of, by_event=False)
        else:
            values = outside_price(session, code, Market.INDEX, series.as_of)
        if len(values):
            given[name] = list(sign * on_days(values, days, gauge_days(code)))
    own = own_volatility_index(market, instrument.symbol, series.currency)
    data = series.to_method_input(
        series=given, scalars={"fear_index_is_own": float(own is not None)}
    )
    return run_methods(("crowd_psychology",), data)["crowd_psychology"]


def options_market(
    session: Session, instrument: Instrument, market: Market, as_of: AsOf
) -> dict[str, float]:
    """What the bubble check asks about options, for the markets that publish it."""
    out = {}
    index = own_volatility_index(market, instrument.symbol, instrument.currency)
    recent = pd.Timestamp(as_of.cutoff - dt.timedelta(days=7))
    if index:
        implied = outside_price(session, index, Market.INDEX, as_of)
        if len(implied) and implied.index[-1] >= recent:
            out["implied_volatility"] = float(implied.iloc[-1]) / 100
    if instrument.symbol == "SPX":
        ratio = published(session, "PUT_CALL", as_of, by_event=False)
        if len(ratio) and ratio.index[-1] >= recent:
            out["call_put_volume_ratio"] = 1 / float(ratio.iloc[-1])
    return out


def dependence(
    session: Session, series: SeriesBundle, market: Market
) -> MethodOutcome | None:
    if is_stablecoin(series.instrument.symbol):
        return None
    instrument, days = series.instrument, _bar_days(series)
    given, rates = {}, []
    for driver in drivers_for(market, instrument.symbol, series.currency):
        if driver.market:
            values = outside_price(session, driver.code, driver.market, series.as_of)
        else:
            # When it happened, not when it was published: this asks what moved together.
            values = published(session, driver.code, series.as_of, by_event=True)
        if values.empty:
            continue
        given[driver.label] = list(on_days(1 / values if driver.inverse else values, days, 7))
        if driver.rate:
            rates.append(driver.label)
    return run_methods(
        ("market_drivers",), series.to_method_input(series=given),
        params_by_method={"market_drivers": {"rates": rates}},
    )["market_drivers"]


# --- putting it in words ------------------------------------------------------


def _peg_points(series: SeriesBundle) -> list[Point]:
    """For a coin held at a dollar: how well it was held, not where it is heading."""
    year = series.close[-365:]
    days = series.timestamps[-365:]
    gaps = [abs(c - 1) for c in year]
    worst = max(range(len(year)), key=gaps.__getitem__)
    now = gaps[-1]
    return [
        Point(
            "price", "caution" if now >= 0.01 else "none",
            f"It is held at one dollar by its issuer and stands at {year[-1]:.4f}.",
        ),
        Point(
            "price", "caution" if gaps[worst] >= 0.01 else "none",
            f"Furthest from a dollar in the past {len(year)} days: {year[worst]:.4f} on "
            f"{days[worst].day} {days[worst]:%b %Y}, judged by daily prices.",
        ),
    ]


def _price_points(bundle: AnalysisBundle, prediction: Prediction) -> list[Point]:
    value, out = bundle.value, []
    calls = [h for h in prediction.horizons if h.direction != "none"]
    for h in calls:
        out.append(Point("price", h.direction, h.text, tested=True))
    distance = (value("moving_averages", "price_vs_sma") or {}).get("200")
    if distance is not None:
        # Closer than three ordinary days' movement could be either side tomorrow.
        clear = abs(distance) > 3 * (value("realized_volatility", "daily_volatility") or 0.0)
        trend = "up" if distance >= 0 else "down"
        out.append(Point(
            "price", trend if clear else "none",
            f"The price is {abs(distance):.0%} {'above' if distance >= 0 else 'below'} its "
            "200-day average"
            + (f", so the long trend is {trend}." if clear else ": no clear long trend."),
        ))
    rsi = value("rsi", "rsi")
    if rsi is not None and not 30 < rsi < 70:
        high = rsi >= 70
        out.append(Point(
            "price", "down" if high else "up",
            f"It has {'risen' if high else 'fallen'} unusually fast in two weeks (RSI {rsi:.0f}).",
        ))
    swings = (value("regime_classification", "diagnostics") or {}).get("volatility_ratio")
    if swings is not None and not 0.7 < swings < 1.3:
        out.append(Point(
            "price", "caution" if swings >= 1.3 else "none",
            f"It is swinging {swings:.1f} times as much as is usual for the past year.",
        ))
    worst, today = value("drawdown", "max_drawdown"), value("drawdown", "current_drawdown")
    if worst is not None and today is not None:
        out.append(Point(
            "price", "caution" if today <= -0.2 else "none",
            f"It stands {abs(today):.0%} below its peak; the deepest fall in the "
            f"{_years(bundle)} looked at was {abs(worst):.0%}.",
        ))
    tail = (value("extreme_value", "historical_var") or {}).get("0.99")
    if tail is not None:
        out.append(Point(
            "price", "none", f"On its worst day in a hundred it lost {abs(tail):.1%} or more.",
        ))
    band = value("bubble_assessment", "vulnerability_band")
    if band and band != "limited":
        score = value("bubble_assessment", "vulnerability_score")
        out.append(Point("price", "caution", f"Bubble check: {band} signs ({score:.0f} of 100)."))
    return out


def _years(bundle: AnalysisBundle) -> str:
    if not bundle.period_start or not bundle.period_end:
        return "period"
    years = round((bundle.period_end - bundle.period_start).days / 365.25)
    return "year" if years <= 1 else f"{years} years"


def _change(value: float) -> str:
    return f"{round(value, 3) + 0.0:+.1%}"


def _crowd_points(mood: MethodOutcome | None, market: Market, symbol: str) -> list[Point]:
    if mood is None or not mood.ok:
        return []
    v = mood.values
    before = v["week_ago"]
    whose = f" on {symbol[:3]} against {symbol[3:]}" if market is Market.FOREX else ""
    text = f"The crowd's mood{whose} is {v['label']} ({v['score']:.0f} of 100"
    text += f", {before:.0f} a week ago)" if before is not None else ")"
    after = next((f for f in v["followed"] if f["bars"] == 21), None)
    if after:
        sure = "a real difference" if abs(after["t"]) >= 2 else "too little to rely on"
        text += (
            f". After {after['episodes']} earlier spells like it the price was "
            f"{_change(after['average_after'])} a month later, against "
            f"{_change(after['average_any_day'])} "
            f"on any day: {sure}"
        )
    extreme = v["label"].startswith("extreme")
    out = [Point("crowd", "caution" if extreme else "none", text + ".")]
    for b in v["behaviours"]:
        if b["present"]:
            out.append(Point("crowd", "caution", f"{b['name']}: {b['measured']}. {b['meaning']}"))
    return out


def _driver_points(found: MethodOutcome | None) -> list[Point]:
    if found is None or not found.ok:
        return []
    v, out = found.values, []
    real = [d for d in v["drivers"] if d["real"]]
    if not real:
        return [Point(
            "drivers", "none",
            "It moves on its own: none of the outside markets tested has a dependable link.",
        )]
    out.append(Point(
        "drivers", "none",
        f"Outside markets explain {v['explained']:.0%} of its weekly movement; the rest is "
        "its own.",
    ))
    for d in real[:3]:
        out.append(Point(
            "drivers", "none",
            f"{d['name']}: when it rises {d['unit']}, this has moved {d['sensitivity']:+.2f}% "
            f"(95% sure between {d['low']:+.2f}% and {d['high']:+.2f}%).",
        ))
    month = v["last_month"]
    if "own" in month:
        top = max(month["from"], key=lambda n: abs(month["from"][n]))
        out.append(Point(
            "drivers", "none",
            f"Past month: moved {month['moved']:+.1f}%, of which {month['from'][top]:+.1f}% came "
            f"from {top} and {month['own']:+.1f}% was its own.",
        ))
    for d in v["leading"]:
        out.append(Point(
            "drivers", "none",
            f"{d['name']} has tended to move a week earlier. Found in this history only, "
            "not confirmed on new data.",
        ))
    return out


def _company_points(bundle: AnalysisBundle, prediction: Prediction) -> list[Point]:
    value, out = bundle.value, []
    growth, margin = (
        value("growth_trajectory", "revenue_growth_latest"), value("profitability", "net_margin"),
    )
    if growth is not None:
        out.append(Point(
            "company", "up" if growth > 0.03 else "down" if growth < 0 else "none",
            f"Sales {'grew' if growth >= 0 else 'fell'} {abs(growth):.0%} in the latest year"
            + (f"; {margin:.0%} of sales is profit." if margin is not None else "."),
        ))
    pe, cash = (
        value("valuation_ratios", "price_to_earnings"),
        value("valuation_ratios", "free_cash_flow_yield"),
    )
    if pe is not None and pe > 0:
        text = f"The price is {pe:.0f} times yearly profit"
        text += f", and spare cash is {cash:.1%} of the price a year." if cash else "."
        out.append(Point("company", "caution" if pe >= 40 else "none", text))
    debt = value("balance_sheet_strength", "net_debt_to_operating_cash_flow")
    if debt is not None and debt >= 4:
        out.append(Point(
            "company", "caution", f"Paying off its debt would take {debt:.0f} years of cash flow.",
        ))
    for filing in prediction.dates.filings[:3]:
        day = filing.event_time
        out.append(Point(
            "company", "none", f"Told the SEC on {day.day} {day:%b}: {filing.title}.",
        ))
    return out


def _news_points(research: Research | None, market: Market) -> list[Point]:
    if research is None or not research.searched:
        return []
    good, bad = research.good, research.bad
    leans = "up" if good >= 2 * max(bad, 1) else "down" if bad >= 2 * max(good, 1) else "none"
    if market in (Market.FOREX, Market.VOLATILITY):
        leans = "none"  # Bad news for one currency is good for the other; fear feeds on it.
    out = [Point("news", leans, f"News: {research.summary}")]
    for item in research.items[:3]:
        moved = ""
        if item.price_move is not None and item.price_move_usual is not None:
            moved = f" Price that day: {item.price_move:+.1%}"
            moved += (
                ", more than usual." if abs(item.price_move_usual) >= 2 else ", nothing unusual."
            )
        by = f"{item.publishers} publishers" if item.publishers > 1 else item.publisher
        out.append(Point("news", "none", f"\u201c{item.title}\u201d ({by}).{moved}"))
    return out


def _watch(events: list[Event], today: dt.date) -> list[str]:
    out = []
    for event in events[:8]:
        away = (event.day - today).days
        when = "today" if away == 0 else "tomorrow" if away == 1 else f"in {away} days"
        sure = "" if event.announced else ", date not confirmed"
        out.append(f"{event.day.day} {event.day:%b} ({when}{sure}): {event.name}. {event.why}")
    return out


def _summary(full: FullAnalysis, today: dt.date) -> str:
    parts = [full.prediction.summary]
    if full.mood is not None and full.mood.ok:
        parts.append(f"Crowd mood: {full.mood.values['label']}.")
    if full.drivers is not None and full.drivers.ok:
        real = [d for d in full.drivers.values["drivers"] if d["real"]]
        if real:
            parts.append(f"It depends most on: {real[0]['name']}.")
    if full.research is not None and full.research.searched:
        parts.append(f"News: {full.research.summary}")
    if full.events:
        nearest = full.events[0]
        away = (nearest.day - today).days
        parts.append(f"Next date: {nearest.name}, in {away} days." if away else
                     f"Today: {nearest.name}.")
    return " ".join(parts)


# --- the whole ----------------------------------------------------------------


def wants_euro(instrument: Instrument) -> bool:
    return "EUR" in (instrument.symbol + instrument.currency).upper()


def _news_and_dates(
    pool: ThreadPoolExecutor, asked: Question, today: dt.date, euro: bool, coin: bool
) -> tuple[Future, Future]:
    return (
        pool.submit(look_up, asked),
        pool.submit(scheduled, today, today + AHEAD, euro=euro, coin=coin),
    )


def full_analysis(
    session: Session,
    instrument: Instrument,
    *,
    as_of: AsOf,
    above: float | None = None,
    live: bool = False,
) -> FullAnalysis:
    """Run every part for one instrument.

    ``live`` fetches what is stale, searches the news and stores the forecasts.
    Without it only stored data is read, as known at ``as_of``, and there is no
    news and no calendar: both exist only in the present.
    """
    market = market_of(instrument.instrument_type, instrument.symbol)
    currency, today = instrument.currency, as_of.cutoff.date()
    missing: list[str] = []
    found = dates = None
    if live:
        asked = question(session, instrument, market, currency)
        with ThreadPoolExecutor(2) as pool:
            jobs = _news_and_dates(
                pool, asked, today, wants_euro(instrument), market is Market.CRYPTO
            )
            missing += refresh(session, instrument, market, currency)
            found, dates = jobs[0].result(), jobs[1].result()
        # What was just stored has to be visible to the reads below.
        as_of = replace(as_of, cutoff=max(as_of.cutoff, now_utc()))

    prediction = predict(session, instrument, as_of=as_of, above=above, store=live)
    start = as_of.cutoff - LOOKBACK
    methods = tuple(dict.fromkeys(
        PAST_METHODS + PRESENT_METHODS + STATISTICAL_METHODS + RISK_METHODS
        + ("bubble_assessment",)
        + (FUNDAMENTAL_METHODS if market is Market.STOCK else ())
    ))
    bundle = analyse(
        session, instrument, as_of=as_of, start=start, end=as_of.cutoff, method_keys=methods,
        include_fundamentals=market is Market.STOCK, purpose="full_analysis",
        extra_scalars=options_market(session, instrument, market, as_of),
    )
    series = load_series(session, instrument, as_of=as_of, start=start, end=as_of.cutoff)
    mood = crowd(session, series, market)
    drivers = dependence(session, series, market)

    research = digest(asked, found, series) if found else None
    events: list[Event] = []
    if dates:
        events, unread = dates
        missing += unread
    if prediction.dates.next_day:
        events = sorted(
            [Event(prediction.dates.next_day, f"{instrument.symbol} results", "earnings",
                   "Its price moves several times further than usual on that day.", "EODHD",
                   announced=prediction.dates.trusted), *events],
            key=lambda e: e.day,
        )

    for outcome in (mood, drivers):
        if outcome is not None and not outcome.ok:
            reason = (outcome.unavailable_reason or "not available").rstrip(".")
            missing.append(f"{outcome.display_name}: {reason}.")
    if research is not None and research.failed:
        missing.append(f"No answer from: {', '.join(research.failed)}.")
    if not live:
        missing.append("News and dates ahead are only looked up in a live analysis.")
    if market is Market.STOCK and bundle.fundamentals_note:
        missing.append(bundle.fundamentals_note)
    if currency.upper() == "INR" or "INR" in instrument.symbol:
        missing.append("The dates of Reserve Bank of India decisions are not in the calendar.")

    out = FullAnalysis(
        prediction=prediction, mood=mood, drivers=drivers, research=research, events=events,
        methods=bundle, missing=list(dict.fromkeys(missing)),
        points=[
            *(_peg_points(series) if is_stablecoin(instrument.symbol)
              else _price_points(bundle, prediction)),
            *_crowd_points(mood, market, instrument.symbol),
            *_driver_points(drivers),
            *_company_points(bundle, prediction), *_news_points(research, market),
        ],
        watch=_watch(events, today),
    )
    out.summary = _summary(out, today)
    return out
