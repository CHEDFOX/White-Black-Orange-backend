"""The price right now, and the day so far, for anything we can name.

Prices come from the instrument's own source where that has them. A US share is
asked for at Alpaca first, wherever its history came from. The official daily
sources (ECB, Cboe's files, the EIA) publish once a day, so those take today's
price from Twelve Data or Yahoo under their name for the same thing. Nothing here
is stored: the finished day arrives through the usual loading, with its history.
When no live source answers, the newest stored close is given and called that.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.calendars import get_calendar
from app.core.errors import NotFoundError, PlatformError
from app.core.logging import get_logger
from app.core.venues import FUTURES
from app.db.models.enums import AdjustmentBasis, InstrumentType
from app.db.models.instrument import Instrument
from app.db.models.market_data import PriceBar
from app.providers.base import MarketDataProvider, ProviderQuote, SupportsQuotes
from app.providers.registry import active_provider_keys, get_provider
from app.services.onboarding import Feed, feed_for, yahoo_index

log = get_logger(__name__)

# Many people watching one symbol cost one call, not one each.
HOLD_SECONDS = 10.0
_MOST_HELD = 2000
_US = frozenset({"XNYS", "XNAS", "ARCX", "XASE", "BATS"})


@dataclass(frozen=True, slots=True)
class LivePrice:
    provider: MarketDataProvider
    quote: ProviderQuote
    # Why this is only the last daily close, when it is.
    fallback: str | None = None


_held: dict[tuple[str, str], tuple[float, LivePrice]] = {}
_lock = threading.Lock()


def _asks(feed: Feed, instrument: Instrument) -> list[tuple[MarketDataProvider, str]]:
    code, kind = instrument.symbol, instrument.instrument_type
    own, names = (feed.provider.key, feed.symbol), []
    if kind == InstrumentType.CURRENCY and len(code) == 6:
        names = [own, ("twelvedata", f"{code[:3]}/{code[3:]}"), ("yahoo_chart", f"{code}=X")]
    elif instrument.calendar_code in _US and kind in (InstrumentType.EQUITY, InstrumentType.ETF):
        names = [("alpaca", code), ("twelvedata", code), own]
    elif feed.source.key == "cboe":
        names = [own, ("yahoo_chart", yahoo_index(code))]
    elif feed.source.key == "eia" and code in FUTURES:
        names = [own, ("yahoo_chart", FUTURES[code][0])]
    else:
        names = [own]
    active = active_provider_keys()
    asks = [
        (feed.provider if key == feed.provider.key else get_provider(key), name)
        for key, name in names if (key, name) == own or key in active
    ]
    return [(p, s) for p, s in asks if isinstance(p, SupportsQuotes)]


def _on_its_chart(quote: ProviderQuote, instrument: Instrument) -> ProviderQuote:
    """The day so far, stamped as this instrument's own daily bars are.

    The ECB's day starts at 14:15 and a currency dealer's at midnight. Without
    this one day would be drawn twice.
    """
    if quote.day is None:
        return quote
    calendar = get_calendar(instrument.calendar_code)
    session = calendar.session(quote.day.event_time.astimezone(calendar.tz).date())
    if session is None:
        return replace(quote, day=None)
    return replace(quote, day=replace(
        quote.day, event_time=session.open_utc, bar_close_time=session.close_utc
    ))


def live_price(session: Session, instrument: Instrument) -> LivePrice:
    feed = feed_for(session, instrument)
    if feed is None:
        raise NotFoundError(f"no source that is switched on has {instrument.symbol}")
    for provider, symbol in _asks(feed, instrument):
        key = (provider.key, symbol)
        with _lock:
            held = _held.get(key)
        if held and time.monotonic() - held[0] < getattr(provider, "hold_seconds", HOLD_SECONDS):
            return held[1]
        try:
            quote = provider.fetch_quote(symbol)  # type: ignore[attr-defined]
        except PlatformError as exc:
            log.warning("live_price_failed", provider=provider.key, error=exc.message)
            continue
        if quote is None or quote.last is None:
            continue
        if provider is not feed.provider:
            quote = _on_its_chart(quote, instrument)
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
