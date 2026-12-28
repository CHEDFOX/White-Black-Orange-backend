"""What surrounds a market: who drives it, how its crowd is placed, how scared it is.

One table says which outside series matter to which market. The rest is getting
them: from the database when they are fresh, from their source when they are
not, and with a note when they cannot be had. A missing condition makes an
answer thinner, never wrong, so nothing in here raises for one.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import PlatformError
from app.core.logging import get_logger
from app.core.timeutil import now_utc
from app.db.models.enums import AdjustmentBasis
from app.db.models.instrument import Instrument
from app.db.models.macro import EconomicObservation, EconomicSeries
from app.forecasting.master.fear import fear_index
from app.forecasting.master.markets import Market
from app.ingestion.instruments import find_instrument
from app.ingestion.macro import ingest_series
from app.ingestion.sources import get_data_source, register_all_known_sources
from app.pit.availability import AsOf
from app.pit.queries import macro_observations_as_of, price_bars_as_of
from app.providers.open_data import CboeProvider
from app.providers.open_series import OPEN_SERIES_PROVIDERS, PutCallProvider, SeriesProvider
from app.services.onboarding import candidates, ensure_instrument

log = get_logger(__name__)

HISTORY = dt.timedelta(days=1500)
# After a try, successful or not, a source is left alone for this long.
_RETRY_SECONDS = 3 * 3600
_CADENCE_DAYS = {"daily": 1, "weekly": 7, "semimonthly": 16}


@dataclass(frozen=True, slots=True)
class Driver:
    """Something a market may depend on."""

    label: str
    code: str
    # Set for a traded price; a published series otherwise.
    market: Market | None = None
    rate: bool = False
    inverse: bool = False


US_STOCKS = Driver("US stock market", "SPX", Market.INDEX)
INDIA_STOCKS = Driver("Indian stock market", "NSEI", Market.INDEX)
RATE_2Y = Driver("US 2-year interest rate", "UST2Y", rate=True)
RATE_10Y = Driver("US 10-year interest rate", "UST10Y", rate=True)
REAL_RATE = Driver("US interest rate after inflation", "TIPS10Y", rate=True)
DOLLAR = Driver("US dollar (against the euro)", "EURUSD", Market.FOREX, inverse=True)
RUPEE = Driver("Rupees per dollar", "USDINR", Market.FOREX)
OIL = Driver("Oil", "BRENT", Market.COMMODITY)
GOLD = Driver("Gold", "XAUUSD", Market.COMMODITY)
BITCOIN = Driver("Bitcoin", "BTC", Market.CRYPTO)
COIN_MONEY = Driver("Money held in stablecoins", "STABLECOINS")
FEAR = Driver("Fear (VIX)", "VIX", Market.INDEX)

_OPTION_INDICES = frozenset({"SPX", "DJX", "RUT", "NSEI"})
_GOLD_SYMBOLS = frozenset({"XAUUSD", "PAXG-USD"})


def drivers_for(market: Market, symbol: str, currency: str) -> list[Driver]:
    code = symbol.upper()
    if market is Market.CRYPTO:
        found = [BITCOIN, COIN_MONEY, US_STOCKS, DOLLAR, REAL_RATE, GOLD]
    elif market is Market.FOREX:
        found = [RATE_2Y, US_STOCKS, FEAR, GOLD, OIL, DOLLAR]
        if {code[:3], code[3:]} == {"EUR", "USD"}:
            found.remove(DOLLAR)
    elif code in _GOLD_SYMBOLS or code.startswith("XA"):
        found = [REAL_RATE, DOLLAR, US_STOCKS, FEAR]
    elif market is Market.COMMODITY:
        found = [US_STOCKS, DOLLAR, RATE_10Y, OIL, GOLD]
    elif currency.upper() == "INR":
        found = [INDIA_STOCKS, US_STOCKS, RUPEE, OIL, RATE_10Y]
    else:
        found = [US_STOCKS, RATE_10Y, DOLLAR, OIL, GOLD]
    # Nothing explains itself, and one kind of oil does not explain the other.
    same = {code, code.removesuffix("-USD")} | ({"BRENT"} if code == "WTI" else set())
    return [d for d in found if d.code not in same]


def gauges_for(market: Market, symbol: str, currency: str) -> dict[str, tuple[str, int]]:
    """Crowd gauges for an instrument: input name -> (series or index, sign)."""
    code, coin = symbol.upper(), symbol.upper().removesuffix("-USD")
    out: dict[str, tuple[str, int]] = {}
    # A calm stock market is good news for one currency of a pair and bad for the other.
    index = None if market is Market.FOREX else fear_index(market, symbol, currency)
    if index:
        out["fear_index"] = (index, 1)
    if index == "VIX":
        out["fear_index_3m"] = ("VIX3M", 1)
        out["put_call"] = ("PUT_CALL", 1)
    if market is Market.CRYPTO:
        out["survey"] = ("CRYPTO_FNG", 1)
        out["funding"] = (f"FUNDING_{coin}", 1)
        if coin in ("BTC", "ETH"):
            out["positioning"] = (f"COT_{coin}", 1)
    elif market is Market.INDEX and currency.upper() == "USD":
        out["positioning"] = ("COT_SPX", 1)
    elif market is Market.STOCK and currency.upper() == "USD":
        out["days_to_cover"] = (f"SHORT_{code}", 1)
    elif market is Market.COMMODITY:
        contract = {
            "BRENT": "WTI", "WTI": "WTI", "NATGAS": "NATGAS", "XAGUSD": "SILVER",
        }.get(code, "GOLD" if code in _GOLD_SYMBOLS else "")
        if contract:
            out["positioning"] = (f"COT_{contract}", 1)
    elif market is Market.FOREX:
        base, quote = code[:3], code[3:]
        known = {"EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD", "MXN"}
        # The contracts are priced in dollars, so only dollar pairs have one.
        if quote == "USD" and base in known:
            out["positioning"] = (f"COT_{base}", 1)
        elif base == "USD" and quote in known:
            out["positioning"] = (f"COT_{quote}", -1)
    return out


def own_volatility_index(market: Market, symbol: str, currency: str) -> str | None:
    """The index measuring this very market's options, not merely the nearest one."""
    if market is Market.COMMODITY or symbol.upper() in _OPTION_INDICES:
        return fear_index(market, symbol, currency)
    return None


@lru_cache(maxsize=1)
def _providers() -> tuple[SeriesProvider, ...]:
    return tuple(adapter() for adapter in OPEN_SERIES_PROVIDERS)


def provider_for(code: str) -> SeriesProvider | None:
    return next((p for p in _providers() if p.find(code)), None)


def gauge_days(code: str) -> int:
    """How old a gauge's reading may be before it no longer counts."""
    provider = provider_for(code)
    return 7 if provider is None else 7 + 2 * _CADENCE_DAYS[provider.series_spec(code).frequency]


_asked: dict[str, float] = {}
_asked_lock = threading.Lock()


def may_ask(key: str) -> bool:
    """Whether a source may be tried now; saying yes counts as the try."""
    with _asked_lock:
        last = _asked.get(key)
        if last is not None and time.monotonic() - last < _RETRY_SECONDS:
            return False
        _asked[key] = time.monotonic()
        return True


def refresh_series(session: Session, codes: Iterable[str], *, backfill: bool = False) -> list[str]:
    """Bring published series up to date; returns notes about what failed.

    Downloads run side by side, writes one after the other: a session belongs
    to one thread. ``backfill`` also fills the series that take a request a day.
    """
    rows = session.execute(
        select(EconomicSeries.series_code, func.max(EconomicObservation.event_time))
        .join(EconomicObservation, EconomicObservation.series_id == EconomicSeries.id)
        .where(EconomicSeries.series_code.in_(list(codes)))
        .group_by(EconomicSeries.series_code)
    )
    newest = {row[0]: row[1] for row in rows}
    now, notes, wanted = now_utc(), [], []
    for code in codes:
        provider = provider_for(code)
        if provider is None:
            continue
        spec, last = provider.series_spec(code), newest.get(code)
        due = dt.timedelta(
            days=_CADENCE_DAYS[spec.frequency] + spec.typical_publication_lag_days
        )
        if last is not None and now - last < due:
            continue
        if last is None and isinstance(provider, PutCallProvider) and not backfill:
            notes.append(f"{spec.title}: not loaded yet; the nightly job fills it.")
            continue
        if may_ask(code):
            # A few days again, in case the newest were corrected.
            start = (last - dt.timedelta(days=10) if last else now - HISTORY).date()
            wanted.append((code, provider, start))
    if not wanted:
        return notes
    if any(get_data_source(session, p.key) is None for _, p, _ in wanted):
        register_all_known_sources(session)
    with ThreadPoolExecutor(6) as pool:
        jobs = [
            (code, p, pool.submit(p.fetch_observations, code, start=start))
            for code, p, start in wanted
        ]
    for code, provider, job in jobs:
        title = provider.series_spec(code).title
        try:
            found = job.result()
        except Exception as exc:
            log.warning("series_failed", series=code, error=type(exc).__name__)
            notes.append(f"{title}: could not be fetched just now.")
            continue
        source = get_data_source(session, provider.key)
        assert source is not None
        ingest_series(
            session, provider=provider, data_source=source, series_code=code, observations=found
        )
        if not found and code not in newest:
            notes.append(f"{title}: the source has nothing for it.")
    session.commit()
    return notes


def _market_to_ask(code: str, market: Market | None) -> Market | None:
    # Cboe's own indices are recognised by name, fear indices among them.
    return None if code in CboeProvider.SERIES else market


def refresh_price(session: Session, code: str, market: Market) -> str | None:
    """Bring an outside price up to date; a note when it cannot be had."""
    if not may_ask(f"price:{code}"):
        return None
    try:
        # A failure takes back its own half-loaded instrument and nothing else.
        with session.begin_nested():
            ensure_instrument(session, code, _market_to_ask(code, market))
    except PlatformError as exc:
        log.info("condition_unavailable", code=code, error=exc.message)
        return f"{code}: no source has it."
    # Released now: two requests loading several of these must not wait on each other.
    session.commit()
    return None


def published(session: Session, code: str, as_of: AsOf, *, by_event: bool) -> pd.Series:
    """A published series as known at the cutoff, dated by event or by publication."""
    rows = macro_observations_as_of(session, code, as_of, lookback=HISTORY).rows
    return pd.Series(
        {(r.event_time if by_event else r.available_at): float(r.value)
         for r in rows if r.value is not None},
        dtype=float,
    ).sort_index()


def closes(session: Session, instrument: Instrument, as_of: AsOf) -> pd.Series:
    """Daily closes as known at the cutoff, dated by the session's day."""
    rows = price_bars_as_of(
        session, instrument.id, as_of, start=as_of.cutoff - HISTORY,
        adjustment_basis=AdjustmentBasis.TOTAL_RETURN,
    ).rows
    return pd.Series({r.event_time: float(r.close) for r in rows}, dtype=float).sort_index()


def outside_price(session: Session, code: str, market: Market | None, as_of: AsOf) -> pd.Series:
    name, _ = candidates(code, _market_to_ask(code, market))
    known = find_instrument(session, name) or find_instrument(session, f"{name}-USD")
    # Gold without a paid key is stored under its token's name.
    if known is None and name == "XAUUSD":
        known = find_instrument(session, "PAXG-USD")
    return pd.Series(dtype=float) if known is None else closes(session, known, as_of)


def on_days(values: pd.Series, days: pd.DatetimeIndex, max_age_days: int) -> pd.Series:
    """The newest value dated on or before each day; NaN once it is too old."""
    if values.empty:
        return pd.Series(float("nan"), index=days)
    dated = values.set_axis(pd.DatetimeIndex(values.index).tz_convert("UTC").normalize())
    dated = dated[~dated.index.duplicated(keep="last")]
    return dated.reindex(
        days, method="ffill", tolerance=pd.Timedelta(days=max_age_days)
    )
