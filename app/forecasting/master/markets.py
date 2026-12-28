"""The markets the predictor knows, and how an instrument is placed in one.

A market is a group of instruments whose prices behave alike enough to be
fitted together. The fitted numbers live in ``weights.json``; what is written
here is only what cannot be learned from prices.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Market(StrEnum):
    STOCK = "stock"
    INDEX = "index"
    CRYPTO = "crypto"
    FOREX = "forex"
    COMMODITY = "commodity"
    VOLATILITY = "volatility"
    # Anything else: fitted on every market together, tested on markets it was
    # never shown (see ``training.unseen_market``).
    OTHER = "other"


class Drift(StrEnum):
    """What a market's central estimate is allowed to rest on."""

    NONE = "none"
    # The long-run reward for holding equities, from index history only. It is
    # never taken from single stocks: the ones we have data for are the winners.
    EQUITY_PREMIUM = "equity_premium"
    # A fitted pull back towards normal. Volatility indices do this; prices of
    # things people can hold do not, or it would be traded away.
    MEAN_REVERSION = "mean_reversion"


@dataclass(frozen=True, slots=True)
class MarketProfile:
    market: Market
    display_name: str
    bars_per_year: int
    drift: Drift
    # Range fitted on every market together. It matched or beat a separate fit
    # everywhere but volatility indices, which behave like nothing else.
    shared: bool = True
    # Shape of outcomes from this market alone, where its tails differ enough.
    own_shape: bool = False


PROFILES: dict[Market, MarketProfile] = {
    p.market: p
    for p in (
        MarketProfile(Market.STOCK, "Stocks", 252, Drift.EQUITY_PREMIUM),
        MarketProfile(Market.INDEX, "Indices and funds", 252, Drift.EQUITY_PREMIUM),
        MarketProfile(Market.CRYPTO, "Crypto", 365, Drift.NONE, own_shape=True),
        MarketProfile(Market.FOREX, "Currencies", 252, Drift.NONE),
        MarketProfile(Market.COMMODITY, "Commodities", 252, Drift.NONE, own_shape=True),
        MarketProfile(
            Market.VOLATILITY, "Volatility indices", 252, Drift.MEAN_REVERSION, shared=False
        ),
        MarketProfile(Market.OTHER, "Other markets", 252, Drift.NONE),
    )
}
# What the shared fit learns from.
SHARED_MARKETS: tuple[Market, ...] = tuple(
    p.market for p in PROFILES.values() if p.shared and p.market is not Market.OTHER
)

_VOLATILITY_SYMBOLS = frozenset({"VIX", "VXN", "RVX", "GVZ", "OVX", "INDIAVIX", "VSTOXX"})

# Yields, a dollar index and futures on them or on shares: filed as an index or
# a commodity, but holding them earns no reward for owning companies.
_NEITHER = frozenset({
    "TNX", "TYX", "FVX", "IRX", "DX-Y.NYB", "DX=F",
    "ES=F", "NQ=F", "YM=F", "RTY=F", "ZB=F", "ZN=F", "ZF=F", "ZT=F",
})

# Metals are quoted like currencies (XAUUSD) but are commodities.
_METAL_CODES = ("XAU", "XAG", "XPT", "XPD")

_BY_TYPE: dict[str, Market] = {
    "equity": Market.STOCK,
    "adr": Market.STOCK,
    "reit": Market.STOCK,
    "etf": Market.INDEX,
    "fund": Market.INDEX,
    "index": Market.INDEX,
    "crypto": Market.CRYPTO,
    "currency": Market.FOREX,
    "commodity": Market.COMMODITY,
    "future": Market.COMMODITY,
}


def market_of(instrument_type: str, symbol: str = "") -> Market:
    """Place an instrument in a market; ``OTHER`` when none fits."""
    code = symbol.upper().replace(" ", "").replace("^", "")
    if code in _VOLATILITY_SYMBOLS and instrument_type == "index":
        return Market.VOLATILITY
    if code in _NEITHER:
        return Market.OTHER
    if instrument_type == "currency" and code.startswith(_METAL_CODES):
        return Market.COMMODITY
    return _BY_TYPE.get(str(instrument_type).lower(), Market.OTHER)
