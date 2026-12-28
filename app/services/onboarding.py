"""Making any instrument available on demand.

Someone asks about "BTC" or "USDINR" or "RELIANCE.NSE". This module works out
which market that is, finds a source that has it, loads its history the first
time and tops it up after that, so a prediction never needs a prior seed run.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import deque
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.calendars import get_calendar
from app.core.coins import ALSO_LISTED, COIN_NAMES, RENAMED, STABLECOINS, coin_of
from app.core.errors import (
    NotFoundError,
    PlatformError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    ValidationError,
)
from app.core.logging import get_logger
from app.core.timeutil import now_utc
from app.db.models.enums import AdjustmentBasis, InstrumentType
from app.db.models.instrument import Instrument, InstrumentCoverage
from app.db.models.market_data import PriceBar
from app.db.models.provider import DataSource
from app.forecasting.master.features import MIN_BARS
from app.forecasting.master.markets import Market, market_of
from app.ingestion.instruments import (
    find_by_provider_identifier,
    find_instrument,
    issuer_from_metadata,
    register_instrument,
)
from app.ingestion.prices import backfill_prices, incremental_update
from app.ingestion.sources import get_data_source, register_all_known_sources
from app.providers.base import MarketDataProvider
from app.providers.open_data import BinanceProvider, CboeProvider, EiaProvider
from app.providers.registry import active_provider_keys, get_provider

log = get_logger(__name__)

HISTORY = dt.timedelta(days=3650)
# A source without the newest bar yet is not asked again for this long.
RETRY_AFTER = dt.timedelta(minutes=15)

# A slash only ever separates the two halves of a pair: BTC/USD.
_SYMBOL = re.compile(r"\^?[A-Z0-9][A-Z0-9&_-]*(\.[A-Z0-9]+)?(/[A-Z]{3,4})?")
_CURRENCIES = frozenset({
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK", "DKK", "INR",
    "CNY", "HKD", "SGD", "KRW", "THB", "IDR", "MYR", "PHP", "ZAR", "TRY", "MXN", "BRL",
    "PLN", "CZK", "HUF", "RON", "ILS", "ISK",
})
_COMMODITY_NAMES = {
    "OIL": "BRENT", "CRUDE": "WTI", "GAS": "NATGAS", "GOLD": "XAUUSD", "SILVER": "XAGUSD",
}


@dataclass(frozen=True, slots=True)
class Feed:
    """Where an instrument's prices come from."""

    provider: MarketDataProvider
    source: DataSource
    symbol: str


@dataclass
class Onboarded:
    instrument: Instrument
    added: bool = False
    bars_added: int = 0
    notes: list[str] = field(default_factory=list)


def guess_market(symbol: str) -> Market:
    text = symbol.strip().upper()
    pair = text.replace("/", "").replace("-", "")
    if len(pair) == 6 and {pair[:3], pair[3:]} <= _CURRENCIES:
        return Market.FOREX
    known_coin = text in COIN_NAMES or text in RENAMED or text in STABLECOINS
    if known_coin or text.endswith(("-USD", "/USD", "USDT")):
        return Market.CRYPTO
    if text.startswith("^") or text in CboeProvider.SERIES:
        return Market.INDEX
    if text in EiaProvider.SERIES or text in _COMMODITY_NAMES or pair in ("XAUUSD", "XAGUSD"):
        return Market.COMMODITY
    return Market.STOCK


def candidates(symbol: str, market: Market | None = None) -> tuple[str, list[tuple[str, str]]]:
    """The name we would store it under, and which source to ask for what."""
    text = symbol.strip().upper()
    if not _SYMBOL.fullmatch(text):
        raise ValidationError(f"{symbol!r} is not a symbol")
    base, _, venue = text.rpartition(".")
    # RELIANCE.NSE names its venue; BRK.B is a share class.
    if base and len(venue) >= 2:
        return base, [("eodhd", text)]
    market = market or guess_market(text)
    if market is Market.CRYPTO:
        coin = BinanceProvider.coin(text)
        coin = RENAMED.get(coin, coin)
        dollars = [("eodhd", f"{coin}-USD.CC"), ("coingecko", coin)]
        # Binance and OKX quote in USDT, which cannot show a stablecoin leaving a dollar.
        tokens = [] if coin in STABLECOINS else [("binance", coin), ("okx_spot", coin)]
        return f"{coin}-USD", [*tokens, *dollars]
    if market is Market.FOREX:
        pair = "".join(ch for ch in text if ch.isalpha())
        return pair, [("ecb", pair), ("eodhd", f"{pair}.FOREX")]
    if market in (Market.INDEX, Market.VOLATILITY):
        code = text.lstrip("^")
        return code, [("cboe", code), ("eodhd", f"{code}.INDX")]
    if market is Market.COMMODITY:
        code = _COMMODITY_NAMES.get(text, text).replace("/", "")
        metal = [("eodhd", f"{code}.FOREX")] if code.startswith("XA") else []
        # Without a paid key, a gold-backed token is the closest free price.
        token = [("binance", "PAXG")] if code in ("XAUUSD", "PAXG", "PAXG-USD") else []
        return code, [*metal, *token, ("eia", code)]
    ticker = re.sub(r"[./]", "-", text)
    return ticker, [("eodhd", f"{ticker}.US"), ("yahoo_chart", ticker)]


def feed_for(session: Session, instrument: Instrument) -> Feed | None:
    """The first usable source that knows this instrument, under its own name for it."""
    for key in active_provider_keys():
        source = get_data_source(session, key)
        provider = get_provider(key)
        if source is None or not provider.capabilities.supports("prices"):
            continue
        for known in instrument.identifiers:
            if known.data_source_id == source.id:
                return Feed(provider, source, known.identifier)
    return None


def _is_behind(session: Session, instrument: Instrument, feed: Feed) -> bool:
    """Whether a session has been published since the newest stored bar."""
    newest = session.execute(
        select(func.max(PriceBar.event_time)).where(
            PriceBar.instrument_id == instrument.id,
            PriceBar.resolution == "1d",
            PriceBar.adjustment_basis == AdjustmentBasis.TOTAL_RETURN,
            PriceBar.superseded_at.is_(None),
        )
    ).scalar_one_or_none()
    if newest is None:
        return True
    now = now_utc()
    lag = getattr(feed.provider, "lag", dt.timedelta(hours=8))
    sessions = get_calendar(instrument.calendar_code).sessions_between(
        newest.date(), now.date()
    )
    if not any(s.open_utc > newest and s.close_utc + lag <= now for s in sessions):
        return False
    checked = session.execute(
        select(func.max(InstrumentCoverage.last_refreshed_at)).where(
            InstrumentCoverage.instrument_id == instrument.id,
            InstrumentCoverage.data_source_id == feed.source.id,
        )
    ).scalar_one_or_none()
    return checked is None or now - checked > RETRY_AFTER


def _top_up(session: Session, found: Onboarded) -> Onboarded:
    feed = feed_for(session, found.instrument)
    if feed is None or not _is_behind(session, found.instrument, feed):
        return found
    try:
        # A failure must not undo what was stored before it.
        with session.begin_nested():
            for basis in (AdjustmentBasis.TOTAL_RETURN, AdjustmentBasis.RAW):
                report = incremental_update(
                    session,
                    provider=feed.provider,
                    data_source=feed.source,
                    instrument=found.instrument,
                    provider_symbol=feed.symbol,
                    adjustment_basis=basis,
                )
                found.bars_added += report.bars_inserted
    except PlatformError as exc:
        # Yesterday's price with a warning beats no answer.
        log.warning("top_up_failed", instrument=found.instrument.symbol, error=exc.message)
        found.notes.append(f"Newer prices could not be fetched just now ({exc.message}).")
    return found


def ensure_instrument(
    session: Session, symbol: str, market: Market | None = None
) -> Onboarded:
    """Return the instrument with current prices, adding it when it is new.

    A ticker no stock source has is tried as a coin, and the notes say which of
    the two was meant whenever it could have been either.
    """
    text = symbol.strip().upper()
    either = market is None and text.isalnum() and guess_market(text) is Market.STOCK
    if either and not find_instrument(session, text) and find_instrument(session, f"{text}-USD"):
        # Found to be a coin before: no need to ask every stock source again.
        market = Market.CRYPTO
    try:
        found = _ensure(session, symbol, market)
    except NotFoundError as missing:
        if not either or market is not None:
            raise
        try:
            found = _ensure(session, symbol, Market.CRYPTO)
        except PlatformError:
            raise missing from None
        found.notes.append(f"No stock source has {text}, so this is the coin with that ticker.")
        return found
    coin = coin_of(found.instrument.symbol)
    asked = BinanceProvider.coin(text)
    if asked in RENAMED and coin == RENAMED[asked]:
        found.notes.append(f"{asked} now trades as {coin}.")
    is_coin = found.instrument.instrument_type == InstrumentType.CRYPTO
    if market is None and is_coin and text == coin and coin in ALSO_LISTED:
        found.notes.append(
            f"{coin} was read as the coin. For the listed share or fund with that ticker, "
            'add "market": "stock".'
        )
    return found


def _ensure(session: Session, symbol: str, market: Market | None) -> Onboarded:
    name, asks = candidates(symbol, market)
    # Two first requests for one symbol would otherwise both register it.
    session.execute(select(func.pg_advisory_xact_lock(func.hashtext(f"onboard:{name}"))))

    known = find_instrument(session, name)
    if known is not None and (
        market is None or market_of(known.instrument_type, known.symbol) is market
    ):
        return _top_up(session, Onboarded(known))

    register_all_known_sources(session)
    active = active_provider_keys()
    tried: list[str] = []
    unreachable = False
    # A coin new to one exchange may be old at the next source.
    needed = now_utc().date() - dt.timedelta(days=MIN_BARS + 5)
    young: list[tuple[str, str]] = []
    queue = deque(asks)
    # Too little history is only settled for when every source has answered:
    # what is stored now is what this coin is read from later.
    while queue or (young and not unreachable):
        settle = not queue
        key, provider_symbol = queue.popleft() if queue else young.pop(0)
        if key not in active:
            tried.append(f"{key}: not switched on")
            continue
        provider = get_provider(key)
        source = get_data_source(session, key)
        assert source is not None
        try:
            resolved = provider.resolve_instrument(provider_symbol)
            reaches = None if settle else getattr(provider, "reaches", None)
            if resolved and reaches and not reaches(resolved.provider_symbol, needed):
                young.append((key, provider_symbol))
                continue
        except PlatformError as exc:
            unreachable = unreachable or isinstance(
                exc, ProviderUnavailableError | ProviderRateLimitError
            )
            tried.append(f"{key}: {exc.message}")
            continue
        if resolved is None:
            demo = getattr(provider, "is_demo", False)
            tried.append(
                f"{key}: does not have {provider_symbol}"
                + (" on the demo key, which covers a handful of symbols" if demo else "")
            )
            continue
        existing = find_by_provider_identifier(session, source.id, resolved.provider_symbol)
        if existing is not None:
            return _top_up(session, Onboarded(existing))

        instrument = register_instrument(
            session, resolved, source, issuer=issuer_from_metadata(session, resolved)
        )
        out = Onboarded(instrument, added=True)
        end = now_utc()
        for basis in (AdjustmentBasis.TOTAL_RETURN, AdjustmentBasis.RAW):
            report = backfill_prices(
                session,
                provider=provider,
                data_source=source,
                instrument=instrument,
                provider_symbol=resolved.provider_symbol,
                start=end - HISTORY,
                end=end,
                adjustment_basis=basis,
            )
            out.bars_added += report.bars_inserted
            out.notes += [n for n in report.notes if n not in out.notes]
        return out

    message = f"no source has {symbol!r} ({'; '.join(tried)})"
    if unreachable:
        raise ProviderUnavailableError(message, details={"tried": tried})
    raise NotFoundError(message, details={"tried": tried})
