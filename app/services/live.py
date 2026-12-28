"""The price right now, and the day so far, for anything we can name.

Prices come from the instrument's own source where that has them. The official
daily sources (ECB, Cboe's files, the EIA) publish once a day, so those take
today's price from Yahoo under its own ticker for the same thing. Nothing here
is stored: the finished day arrives through the usual loading, with its history.
When no live source answers, the newest stored close is given and called that.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, PlatformError
from app.core.logging import get_logger
from app.core.venues import FUTURES
from app.db.models.enums import AdjustmentBasis
from app.db.models.instrument import Instrument
from app.db.models.market_data import PriceBar
from app.providers.base import MarketDataProvider, ProviderQuote, SupportsQuotes
from app.providers.registry import active_provider_keys, get_provider
from app.services.onboarding import Feed, feed_for, yahoo_index

log = get_logger(__name__)

# Many people watching one symbol cost one call, not one each.
HOLD_SECONDS = 10.0
_MOST_HELD = 2000


@dataclass(frozen=True, slots=True)
class LivePrice:
    provider: MarketDataProvider
    quote: ProviderQuote
    # Why this is only the last daily close, when it is.
    fallback: str | None = None


_held: dict[tuple[str, str], tuple[float, LivePrice]] = {}
_lock = threading.Lock()


def _asks(feed: Feed, instrument: Instrument) -> list[tuple[MarketDataProvider, str]]:
    asks = [(feed.provider, feed.symbol)]
    code = instrument.symbol
    ticker = {
        "ecb": f"{code}=X",
        "cboe": yahoo_index(code),
        "eia": FUTURES[code][0] if code in FUTURES else None,
    }.get(feed.source.key)
    if ticker and "yahoo_chart" in active_provider_keys():
        asks.append((get_provider("yahoo_chart"), ticker))
    return [(p, s) for p, s in asks if isinstance(p, SupportsQuotes)]


def live_price(session: Session, instrument: Instrument) -> LivePrice:
    feed = feed_for(session, instrument)
    if feed is None:
        raise NotFoundError(f"no source that is switched on has {instrument.symbol}")
    for provider, symbol in _asks(feed, instrument):
        key = (provider.key, symbol)
        with _lock:
            held = _held.get(key)
        if held and time.monotonic() - held[0] < HOLD_SECONDS:
            return held[1]
        try:
            quote = provider.fetch_quote(symbol)  # type: ignore[attr-defined]
        except PlatformError as exc:
            log.warning("live_price_failed", provider=provider.key, error=exc.message)
            continue
        if quote is None or quote.last is None:
            continue
        found = LivePrice(provider, quote)
        with _lock:
            if len(_held) >= _MOST_HELD:
                _held.clear()
            _held[key] = (time.monotonic(), found)
        return found
    return _last_close(session, instrument, feed)


def _last_close(session: Session, instrument: Instrument, feed: Feed) -> LivePrice:
    bars = session.execute(
        select(PriceBar)
        .where(
            PriceBar.instrument_id == instrument.id,
            PriceBar.resolution == "1d",
            PriceBar.adjustment_basis == AdjustmentBasis.RAW,
            PriceBar.superseded_at.is_(None),
        )
        .order_by(PriceBar.event_time.desc())
        .limit(2)
    ).scalars().all()
    if not bars:
        raise NotFoundError(f"no price is stored for {instrument.symbol}")
    quote = ProviderQuote(
        event_time=bars[0].bar_close_time,
        currency=bars[0].currency,
        last=bars[0].close,
        previous_close=bars[1].close if len(bars) > 1 else None,
    )
    return LivePrice(
        feed.provider, quote,
        "No live source answered for this, so it is the last daily price. The time says when.",
    )
