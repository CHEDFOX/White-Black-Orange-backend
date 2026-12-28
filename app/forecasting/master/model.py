"""How a fitted market turns features into a distribution of returns.

One market and one horizon is one :class:`Fit`: a handful of plain numbers that
serialise to JSON and can be read by eye. The forecast has two parts, fitted and
judged separately:

* **range** -- how far the price may move. Recent movement at several speeds
  predicts coming movement in every market tested, so this part is always on.
* **centre** -- which way. Zero unless the market has a drift that survived
  walk-forward testing (``markets.Drift``).

The shape comes from what actually happened in training: the quantiles of past
outcomes divided by the range predicted for them, so fat tails are measured
rather than assumed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.forecasting.master.fear import FEAR_FEATURES
from app.forecasting.master.features import LEVEL_FEATURES
from app.forecasting.master.markets import Drift

# Fitted numbers and the track record behind them; ``scripts/train_master.py``.
WEIGHTS_PATH = Path(__file__).with_name("weights.json")

LEVELS = np.round(np.arange(0.01, 1.0, 0.01), 2)
CENTRE_FEATURES = (*LEVEL_FEATURES, "range_level")
# Log variance of a market moving about 1% a day: the level is measured from here.
_LEVEL_ZERO = -9.2


def range_matrix(
    rows: pd.DataFrame, *, use_level: bool, use_fear: bool = False
) -> np.ndarray:
    """Range features relative to the past year, plus how high that year was.

    Relative, so currencies moving 0.5% a day and coins moving 5% can share one
    fit. ``use_level`` is off for the fit that serves unknown markets.
    """
    year = rows["v252"].to_numpy()
    cols = [rows[name].to_numpy() for name in FEAR_FEATURES] if use_fear else []
    cols += [
        rows[name].to_numpy() - year for name in ("v5", "v21", "v63", "v1260", "ewma")
    ]
    cols += [rows["downside"].to_numpy(), rows["intraday"].to_numpy()]
    if use_level:
        cols.append(year - _LEVEL_ZERO)
    cols.append(np.ones(len(rows)))
    return np.column_stack(cols)


def centre_matrix(rows: pd.DataFrame) -> np.ndarray:
    cols = [rows[name].to_numpy() for name in LEVEL_FEATURES]
    cols += [rows["v252"].to_numpy() - rows["v1260"].to_numpy(), np.ones(len(rows))]
    return np.column_stack(cols)


@dataclass
class Fit:
    """Everything needed to forecast one market at one horizon."""

    bars: int
    range_weights: list[float]
    use_level: bool
    # Share of the fitted range against the plain one-year range.
    blend: float
    # Outcome / predicted range, at each of ``LEVELS``, median removed.
    shape: list[float]
    spread: float
    drift: str = Drift.NONE
    # Expected simple return per bar from holding equities (EQUITY_PREMIUM).
    premium: float = 0.0
    centre_weights: list[float] = field(default_factory=list)
    # Also reads the options market's fear (``fear.FEAR_FEATURES``).
    use_fear: bool = False

    def sigma(self, rows: pd.DataFrame) -> np.ndarray:
        """Predicted range over the horizon, before the shape is applied."""
        year = rows["v252"].to_numpy()
        matrix = range_matrix(rows, use_level=self.use_level, use_fear=self.use_fear)
        fitted = matrix @ np.asarray(self.range_weights)
        return np.exp((year + self.blend * fitted) / 2.0) * np.sqrt(self.bars)

    def centre(self, rows: pd.DataFrame, sigma: np.ndarray) -> np.ndarray:
        """Median log return over the horizon."""
        if self.drift == Drift.EQUITY_PREMIUM:
            # The median log return sits below the mean simple return by half
            # the variance: the more a stock swings, the less of the reward its
            # typical holder keeps.
            # Never below zero: the premium is a reason to lean up, and its
            # absence is not a reason to lean down.
            return np.maximum(
                self.premium * self.bars - 0.5 * (sigma * self.spread) ** 2, 0.0
            )
        if self.drift == Drift.MEAN_REVERSION and self.centre_weights:
            pull = centre_matrix(rows) @ np.asarray(self.centre_weights)
            return np.clip(pull, -1.0, 1.0) * sigma * self.spread
        return np.zeros(len(rows))

    def quantiles(
        self, centre: np.ndarray, sigma: np.ndarray, levels: np.ndarray
    ) -> np.ndarray:
        shape = np.interp(levels, LEVELS, np.asarray(self.shape))
        return centre[:, None] + sigma[:, None] * shape[None, :]

    def cdf(self, centre: float, sigma: float, value: float) -> float:
        """Chance the outcome is below ``value``."""
        z = (value - centre) / sigma
        return float(np.interp(z, np.asarray(self.shape), LEVELS))

    def as_dict(self) -> dict:
        out = asdict(self)
        for key in ("range_weights", "shape", "centre_weights"):
            out[key] = [round(float(v), 6) for v in out[key]]
        out["spread"] = round(self.spread, 6)
        out["premium"] = round(self.premium, 9)
        out["drift"] = str(self.drift)
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> Fit:
        return cls(**raw)


@lru_cache(maxsize=1)
def load_weights() -> dict:
    return json.loads(WEIGHTS_PATH.read_text())
