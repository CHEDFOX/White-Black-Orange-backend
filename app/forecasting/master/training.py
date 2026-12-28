"""Fitting the predictor, and finding out honestly whether it works.

The order matters more than the models:

1. Every choice (features, blends, which market may have a drift) is made on
   outcomes that resolve before ``EXAM_START``.
2. Scores come from walk-forward testing: each year is predicted by weights
   fitted only on outcomes already known when that year began.
3. The exam, everything from ``EXAM_START`` on, is scored once with those
   choices frozen. Its numbers are what the product may quote.
4. Only then are the final weights fitted on all the history.

Data comes as one CSV per series, ``<market>__<symbol>.csv``, with ``date`` and
``close`` and optionally ``high`` and ``low``. The files are not kept in the
repository: most sources do not allow redistribution.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from app.forecasting.base import DEFAULT_QUANTILES
from app.forecasting.master.features import (
    LEVEL_FEATURES,
    MIN_BARS,
    RANGE_FEATURES,
    compute,
)
from app.forecasting.master.markets import PROFILES, SHARED_MARKETS, Drift, Market
from app.forecasting.master.model import LEVELS, Fit, centre_matrix, range_matrix

EXAM_START = pd.Timestamp("2024-01-01")
HORIZON_BARS: dict[str, int] = {"1d": 1, "5d": 5, "1mo": 21, "3mo": 63}
_Q = np.asarray(DEFAULT_QUANTILES)
_NORMAL = norm.ppf(_Q)

# Chosen on outcomes before EXAM_START: the share of the fitted range that
# scored best walk-forward, per horizon.
BLEND: dict[str, float] = {"1d": 1.0, "5d": 0.7, "1mo": 0.7, "3mo": 0.7}
# Part of the index's past reward that is expected to continue.
PREMIUM_KEPT = 1.0
PULL_KEPT = 0.75


def load_panel(folder: Path) -> pd.DataFrame:
    """Features and outcomes for every series in ``folder``, stacked."""
    parts = []
    for path in sorted(folder.glob("*__*.csv")):
        market, symbol = path.stem.split("__", 1)
        raw = pd.read_csv(path, parse_dates=["date"]).drop_duplicates("date")
        raw = raw.sort_values("date").reset_index(drop=True)
        if len(raw) < MIN_BARS + 30:
            continue
        has_range = {"high", "low"} <= set(raw.columns)
        rows = compute(
            raw["close"],
            raw["high"] if has_range else None,
            raw["low"] if has_range else None,
        )
        rows["date"], rows["market"], rows["symbol"] = raw["date"], market, symbol
        rows["row"] = np.arange(len(rows))
        for label, bars in HORIZON_BARS.items():
            rows[f"y_{label}"] = rows["log_price"].shift(-bars) - rows["log_price"]
            rows[f"rv_{label}"] = np.log(
                (rows["ret"] ** 2).rolling(bars).mean().shift(-bars) + 1e-10
            )
            rows[f"known_{label}"] = rows["date"].shift(-bars)
        parts.append(rows)
    panel = pd.concat(parts, ignore_index=True)
    needed = [*RANGE_FEATURES, *LEVEL_FEATURES, "base"]
    return panel[panel["base"] > 0].dropna(subset=needed).reset_index(drop=True)


def rows_for(panel: pd.DataFrame, label: str) -> pd.DataFrame:
    """Rows with a known outcome; every fifth bar beyond one day, as they overlap."""
    rows = panel.dropna(subset=[f"y_{label}", f"rv_{label}"])
    return rows if HORIZON_BARS[label] == 1 else rows[rows["row"] % 5 == 0]


def ridge(x: np.ndarray, y: np.ndarray, strength: float, w: np.ndarray) -> np.ndarray:
    """Weighted ridge; the last column is the intercept and is not shrunk."""
    gram = (x * w[:, None]).T @ x
    idx = np.arange(x.shape[1] - 1)
    gram[idx, idx] += strength * w.sum()
    return np.linalg.solve(gram, (x * w[:, None]).T @ y)


def equity_premium(panel: pd.DataFrame, before: pd.Timestamp) -> float:
    """Mean simple return per bar of the indices, each date counted once."""
    rows = panel[(panel["market"] == Market.INDEX) & (panel["date"] < before)]
    if rows.empty:
        return 0.0
    return float((np.exp(rows["ret"]) - 1.0).groupby(rows["date"]).mean().mean())


def fit(
    train: pd.DataFrame,
    label: str,
    *,
    drift: Drift,
    premium: float = 0.0,
    use_level: bool = True,
    blend: float | None = None,
    own: pd.DataFrame | None = None,
) -> Fit:
    """Fit the range on ``train`` and, when given, the shape on ``own`` rows."""
    bars = HORIZON_BARS[label]
    share = BLEND[label] if blend is None else blend
    # Each market counts the same however many series it has.
    weight = 1.0 / train.groupby("market")["row"].transform("size").to_numpy()
    weight = weight / weight.mean()

    outcome = train[f"y_{label}"].to_numpy()
    year = train["v252"].to_numpy()
    moved = train[f"rv_{label}"].to_numpy()
    moved = np.maximum(moved, np.quantile(moved, 0.05)) - year
    weights = ridge(range_matrix(train, use_level=use_level), moved, 1e-3, weight)

    out = Fit(bars, weights.tolist(), use_level, share, [], 1.0, drift, premium)
    if own is not None:
        train, weight = own, np.ones(len(own))
        outcome = train[f"y_{label}"].to_numpy()
    sigma = out.sigma(train)
    z = outcome / sigma
    lo, hi = np.quantile(z, [0.005, 0.995])
    out.spread = float(np.std(np.clip(z, lo, hi)))
    if drift == Drift.MEAN_REVERSION:
        target = np.clip(z / out.spread, -4, 4)
        pull = ridge(centre_matrix(train), target, 0.05, weight)
        out.centre_weights = (PULL_KEPT * pull).tolist()
    residual = (outcome - out.centre(train, sigma)) / sigma
    shape = np.quantile(residual, LEVELS)
    out.shape = (shape - np.interp(0.5, LEVELS, shape)).tolist()
    return out


def crps(quantiles: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Vectorised twin of ``evaluation.crps_from_quantiles``."""
    miss = outcome[:, None] - quantiles
    loss = np.where(miss >= 0, _Q * miss, (_Q - 1.0) * miss)
    return 2.0 * ((loss[:, 1:] + loss[:, :-1]) / 2.0 * np.diff(_Q)).sum(1) / (_Q[-1] - _Q[0])


def predict(model: Fit, rows: pd.DataFrame, label: str) -> pd.DataFrame:
    """Forecast ``rows`` and score them beside the old engine's random walk."""
    outcome = rows[f"y_{label}"].to_numpy()
    sigma = model.sigma(rows)
    centre = model.centre(rows, sigma)
    q = model.quantiles(centre, sigma, _Q)
    old = rows["base"].to_numpy() * np.sqrt(model.bars)
    z0 = -centre / sigma
    return pd.DataFrame(
        {
            "date": rows["date"].to_numpy(),
            "symbol": rows["symbol"].to_numpy(),
            "outcome": outcome,
            "score": crps(q, outcome),
            "score_flat": crps(model.quantiles(0 * centre, sigma, _Q), outcome),
            "score_old": crps(old[:, None] * _NORMAL, outcome),
            "in80": (outcome >= q[:, 1]) & (outcome <= q[:, 5]),
            "in90": (outcome >= q[:, 0]) & (outcome <= q[:, 6]),
            "up": 1.0 - np.interp(z0, np.asarray(model.shape), LEVELS),
        }
    )


def fit_market(
    history: pd.DataFrame,
    market: Market,
    label: str,
    *,
    premium: float,
    without: Market | None = None,
) -> Fit | None:
    """Fit ``market`` as its profile says; None when there is too little history.

    ``without`` keeps one market out of the shared fit, to test how the
    predictor does on a market it has never seen.
    """
    profile = PROFILES[market]
    sources = [m for m in SHARED_MARKETS if m != without] if profile.shared else [market]
    train = history[history["market"].isin(sources)]
    own = history[history["market"] == market] if profile.own_shape else None
    if len(train) < 500 or (own is not None and len(own) < 500):
        return None
    return fit(
        train,
        label,
        drift=profile.drift,
        premium=PREMIUM_KEPT * premium,
        use_level=not profile.shared,
        own=own,
    )


def walk_forward(
    panel: pd.DataFrame, market: Market, label: str, *, first: int, last: int
) -> pd.DataFrame:
    """Predict each year ``first``..``last`` with weights fitted before it began."""
    rows = rows_for(panel, label)
    out = []
    for year in range(first, last + 1):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        test = rows[
            (rows["market"] == market) & (rows["date"] >= start) & (rows["date"] < end)
        ]
        # An outcome not yet known on 1 January cannot teach anything about it.
        history = rows[rows[f"known_{label}"] < start]
        model = fit_market(history, market, label, premium=equity_premium(panel, start))
        if model is not None and len(test) >= 10:
            out.append(predict(model, test, label))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def unseen_market(
    panel: pd.DataFrame, market: Market, label: str, *, first: int, last: int
) -> pd.DataFrame:
    """Predict ``market`` with weights that never learned from it.

    What stands behind ``Market.OTHER``: evidence that the skill carries over.
    """
    rows = rows_for(panel, label)
    out = []
    for year in range(first, last + 1):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        test = rows[
            (rows["market"] == market) & (rows["date"] >= start) & (rows["date"] < end)
        ]
        history = rows[rows[f"known_{label}"] < start]
        model = fit_market(history, Market.OTHER, label, premium=0.0, without=market)
        if model is not None and len(test) >= 10:
            out.append(predict(model, test, label))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def gain(scored: pd.DataFrame, better: str, worse: str, bars: int) -> tuple[float, float]:
    """Improvement of one score over another, and its t-statistic.

    Forecasts on the same day, or whose horizons overlap, are not separate
    evidence: they are averaged into blocks longer than the horizon first.
    """
    diff = (scored[worse] - scored[better]) / scored["score_old"].mean()
    by_day = diff.groupby(scored["date"]).mean()
    days = (by_day.index - pd.Timestamp("1970-01-01")).days
    block = by_day.groupby(np.asarray(days) // int(np.ceil(max(bars, 5) * 7 / 5))).mean()
    spread = block.std(ddof=1)
    t = float(block.mean() / (spread / np.sqrt(len(block)))) if len(block) > 3 and spread else 0.0
    return float(diff.mean()), t


def evidence(scored: pd.DataFrame, bars: int) -> dict:
    """The track record a forecast is shown with."""
    if scored.empty:
        return {"forecasts": 0}
    skill, t = gain(scored, "score", "score_old", bars)
    centre_skill, centre_t = gain(scored, "score", "score_flat", bars)
    called = scored[(scored["up"] - 0.5).abs() >= 0.05]
    hits = (called["up"] > 0.5) == (called["outcome"] > 0)
    rose = float((scored["outcome"] > 0).mean())
    return {
        "forecasts": len(scored),
        "series": int(scored["symbol"].nunique()),
        "from": str(scored["date"].min().date()),
        "to": str(scored["date"].max().date()),
        "skill": round(skill, 4),
        "skill_t": round(t, 1),
        "direction_skill": round(centre_skill, 4),
        "direction_t": round(centre_t, 1),
        "direction_calls": len(called),
        "direction_hit_rate": round(float(hits.mean()), 3) if len(called) else None,
        "rose": round(rose, 3),
        "inside_80": round(float(scored["in80"].mean()), 3),
        "inside_90": round(float(scored["in90"].mean()), 3),
    }


def today() -> str:
    return dt.datetime.now(dt.UTC).date().isoformat()
