"""How nervous the options market is, as an input to the range.

An option's price contains a forecast of movement made by people with money at
stake. The volatility indices publish it. Two numbers are taken from one: how
high it is against its own past year, and how much it rose this week. Both are
differences of logs, so an index at 15 and one at 40 can share one fit.

This only says how *far* a price may go. Fear was tested as a guide to *which
way* as well, and failed (docs/ANALYSIS.md).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from app.forecasting.master.markets import Market

FEAR_FEATURES = ("fear_level", "fear_change")
# An index value older than this says nothing about today.
MAX_AGE = dt.timedelta(days=7)

_OWN_INDEX = {
    "DJX": "VXD", "DIA": "VXD", "RUT": "RVX", "IWM": "RVX",
    "BRENT": "OVX", "WTI": "OVX", "XAUUSD": "GVZ", "PAXG-USD": "GVZ",
}


def fear_index(market: Market, symbol: str, currency: str) -> str | None:
    """The volatility index that speaks for an instrument; None when none was tested.

    Crypto has one too, but it did not improve the range there.
    """
    own = _OWN_INDEX.get(symbol.upper())
    if own:
        return own
    if market in (Market.STOCK, Market.INDEX):
        return {"USD": "VIX", "INR": "INDIAVIX"}.get(currency.upper())
    return "VIX" if market is Market.FOREX else None


def fear_features(values: pd.Series) -> pd.DataFrame:
    """Both features for every day of an index, indexed as ``values`` is."""
    # Twice the log: the range is fitted as a variance.
    level = 2.0 * np.log(values.astype(float))
    return pd.DataFrame(
        {
            "fear_level": level - level.rolling(252, min_periods=120).mean(),
            "fear_change": level.diff(5),
        }
    ).dropna()


def as_known(features: pd.DataFrame, moments: pd.DatetimeIndex) -> pd.DataFrame:
    """The newest row known at each moment, NaN once it is too old."""
    at = features.index.searchsorted(moments, side="right") - 1
    out = features.reindex(features.index[np.maximum(at, 0)]).set_axis(moments)
    age = moments - features.index[np.maximum(at, 0)]
    out[(at < 0) | (age > MAX_AGE)] = np.nan
    return out
