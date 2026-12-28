"""What is measured from a price history.

Training and serving both call :func:`compute`, so a fitted weight can never be
applied to a feature computed in a slightly different way. Every value at row
``t`` uses rows up to and including ``t`` and nothing later;
``tests/unit/test_master.py`` checks that by cutting the history short.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

_EPS = 1e-10

# How much it has been moving, over a week to five years, and how.
RANGE_FEATURES = ("v5", "v21", "v63", "v252", "v1260", "ewma", "downside", "intraday")
# Where it stands against its own past, in units of its usual movement.
LEVEL_FEATURES = (
    "m5", "m21", "m63", "m126", "m252", "ma50", "ma200", "below_high", "v_ratio",
)
MIN_BARS = 260


def compute(
    close: Sequence[float],
    high: Sequence[float] | None = None,
    low: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Features for every row of a history; NaN where there is too little of it."""
    price = np.log(pd.Series(np.asarray(close, dtype=float)))
    ret = price.diff()
    sq = ret**2
    out = pd.DataFrame(index=price.index)

    for k in (5, 21, 63, 252):
        out[f"v{k}"] = np.log(sq.rolling(k, min_periods=int(k * 0.8)).mean() + _EPS)
    out["v1260"] = np.log(sq.rolling(1260, min_periods=252).mean() + _EPS)
    out["ewma"] = np.log(sq.ewm(alpha=0.06, min_periods=30).mean() + _EPS)
    down = (ret.clip(upper=0) ** 2).rolling(21).mean()
    out["downside"] = down / (sq.rolling(21).mean() + _EPS) - 0.5

    out["intraday"] = 0.0
    if high is not None and low is not None and len(high) == len(price) == len(low):
        hi, lo = np.asarray(high, dtype=float), np.asarray(low, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            span = np.log(hi / lo) ** 2 / (4 * np.log(2))
        span = pd.Series(np.where(np.isfinite(span), span, np.nan))
        out["intraday"] = (
            (np.log(span.rolling(5).mean() + _EPS) - out["v5"]).clip(-2, 2).fillna(0.0)
        )

    unit = np.sqrt(np.exp(out["v252"]))
    for k in (5, 21, 63, 126, 252):
        out[f"m{k}"] = ((price - price.shift(k)) / (unit * np.sqrt(k))).clip(-4, 4)
    for k in (50, 200):
        out[f"ma{k}"] = ((price - price.rolling(k).mean()) / (unit * np.sqrt(k))).clip(-4, 4)
    out["below_high"] = (
        (price - price.rolling(252).max()) / (unit * np.sqrt(252))
    ).clip(-4, 0)
    out["v_ratio"] = (out["v21"] - out["v252"]).clip(-3, 3)
    # The old engine's yardstick: one year's plain volatility.
    out["base"] = ret.rolling(252, min_periods=200).std()
    out["ret"] = ret
    out["log_price"] = price
    return out
