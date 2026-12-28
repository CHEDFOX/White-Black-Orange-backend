"""What the crowd is feeling and doing, measured rather than read into a chart.

Two questions, kept apart:

* **Mood.** Each gauge is compared with its own past three years and becomes a
  percentile, 0 the most fearful it has been and 100 the greediest. Gauges that
  measure the same thing share one vote, so five versions of the VIX cannot
  outvote everything else. The votes are averaged, and the average is again
  ranked against its own past. A score of 10 therefore means one thing in every
  market: more fearful than on nine days in ten.
* **Behaviour.** Known habits of crowds, such as panic selling or chasing, each
  with a rule in numbers that is either met today or not.

Neither is a forecast. ``psychology_record.json`` holds the test of whether the
mood says which way a price goes next; it did not pass (docs/ANALYSIS.md).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.analysis.registry import MethodInput, MethodSpec, register_method

RECORD_PATH = Path(__file__).with_name("psychology_record.json")

# Three years to compare with; at least one before a rank means anything.
_WINDOW, _MIN_WINDOW = 756, 252
MIN_BARS = 520
_BANDS = (
    (10.0, "extreme fear"), (30.0, "fear"), (70.0, "neutral"), (90.0, "greed"),
    (100.0, "extreme greed"),
)
HORIZONS = (5, 21)

# Gauge -> (group, sign, what it is). Sign +1: a high reading is greed.
GAUGES: dict[str, tuple[str, int, str]] = {
    "trend": ("price", 1, "Price against its half-year average"),
    "near_high": ("price", 1, "Closeness to the one-year high"),
    "in_profit": ("holders", 1, "Share of the past year's buyers now in profit"),
    "calm": ("movement", -1, "How much the price has been swinging"),
    "buying": ("flow", 1, "Share of volume traded on rising days"),
    "fear_index": ("options", -1, "Volatility index: the price of protection"),
    "fear_premium": ("options", -1, "Protection priced above the swings actually seen"),
    "fear_slope": ("options", -1, "Fear about this month against the next three"),
    "put_call": ("options", -1, "Puts traded per call"),
    "positioning": ("positioning", 1, "Speculators' net bets in futures"),
    "funding": ("positioning", 1, "What buyers on borrowed money pay"),
    "days_to_cover": ("positioning", -1, "Shares sold short, in days of trading"),
    "survey": ("survey", 1, "Published Fear & Greed index"),
}
# Series a caller may supply, aligned to the bars, NaN where unknown.
INPUT_SERIES = (
    "fear_index", "fear_index_3m", "put_call", "positioning", "funding", "days_to_cover",
    "survey",
)


def label_of(score: float) -> str:
    return next(name for top, name in _BANDS if score <= top)


def _rank(values: pd.Series, minimum: int = _MIN_WINDOW) -> pd.Series:
    """Percentile of each value in its own trailing window, ties in the middle."""
    window = values.rolling(_WINDOW, min_periods=minimum)
    below, up_to = window.rank(method="min"), window.rank(method="max")
    return ((below + up_to) / 2 - 0.5) / window.count() * 100


def holders_in_profit(close: np.ndarray, volume: np.ndarray, window: int = 252) -> np.ndarray:
    """Share of the last ``window`` bars' volume that changed hands below today's price."""
    out = np.full(len(close), np.nan)
    for i in range(window - 1, len(close)):
        past, traded = close[i - window + 1 : i + 1], volume[i - window + 1 : i + 1]
        total = traded.sum()
        if total > 0:
            out[i] = 100 * traded[past < close[i]].sum() / total
    return out


def measure(data: MethodInput) -> pd.DataFrame:
    """Every gauge's raw value on every bar."""
    close = pd.Series(np.asarray(data.close, dtype=float))
    ret = np.log(close).diff()
    usual = ret.rolling(252, min_periods=120).std()
    volume = pd.Series([np.nan if v is None else float(v) for v in data.volume], dtype=float)
    traded = len(volume) == len(close) and (volume.tail(252) > 0).mean() > 0.9
    weight = volume.fillna(0.0) if traded else pd.Series(np.ones(len(close)))

    out = pd.DataFrame(index=close.index)
    log = np.log(close)
    out["trend"] = (log - log.rolling(125).mean()) / (usual * math.sqrt(125))
    out["near_high"] = 100 * close / close.rolling(252, min_periods=200).max()
    out["in_profit"] = holders_in_profit(close.to_numpy(), weight.to_numpy())
    out["calm"] = ret.rolling(21).std() * math.sqrt(data.trading_days_per_year) * 100
    if traded:
        rising = weight.where(ret > 0, 0.0).rolling(21).sum()
        out["buying"] = 100 * rising / weight.rolling(21).sum()
    given = {
        k: pd.Series(np.asarray(data.series[k], dtype=float))
        for k in INPUT_SERIES
        if len(data.series.get(k, ())) == len(close)
    }
    for name in ("fear_index", "put_call", "positioning", "funding", "days_to_cover", "survey"):
        if name in given:
            out[name] = given[name]
    if "put_call" in out:
        out["put_call"] = out["put_call"].rolling(10, min_periods=7).mean()
    # Only against the swings of the market the index is about.
    if "fear_index" in given and data.scalars.get("fear_index_is_own"):
        out["fear_premium"] = given["fear_index"] - out["calm"]
    if "fear_index" in given and "fear_index_3m" in given:
        out["fear_slope"] = given["fear_index"] / given["fear_index_3m"]
    return out


def mood_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Each gauge as a percentile, their grouped average, and the final score."""
    ranks = pd.DataFrame(index=raw.index)
    for name in raw:
        # Three months is all the history some sources keep.
        ranked = _rank(raw[name], 60 if name == "funding" else _MIN_WINDOW)
        ranks[name] = ranked if GAUGES[name][1] > 0 else 100 - ranked
    groups = ranks.T.groupby(lambda name: GAUGES[name][0]).mean().T
    average = groups.mean(axis=1).where(groups.notna().sum(axis=1) >= 3)
    ranks["average"] = average
    ranks["score"] = _rank(average)
    return ranks


def what_followed(
    log_price: np.ndarray, score: np.ndarray, today: str, bars: int
) -> dict[str, Any] | None:
    """Returns after days with today's mood, against all days.

    Days in a row share most of their outcome, so uncertainty is taken from
    blocks longer than the horizon, not from the number of days.
    """
    ahead = np.full(len(log_price), np.nan)
    ahead[:-bars] = log_price[bars:] - log_price[:-bars]
    known = ~np.isnan(ahead) & ~np.isnan(score)
    # The last few outcomes include today and are not in ``known`` anyway.
    same = np.array([not np.isnan(s) and label_of(s) == today for s in score]) & known
    if same.sum() < 10 or known.sum() < 252:
        return None
    base = ahead[known].mean()
    excess = np.where(same, ahead - base, 0.0)[known]
    block = np.arange(known.sum()) // max(2 * bars, 10)
    sums = np.bincount(block, weights=excess)
    error = math.sqrt((sums**2).sum()) / same.sum()
    difference = excess.sum() / same.sum()
    starts = np.flatnonzero(same & ~np.r_[False, same[:-1]])
    return {
        "bars": bars,
        "days": int(same.sum()),
        "episodes": len(starts),
        "average_after": float(np.expm1(ahead[same].mean())),
        "average_any_day": float(np.expm1(base)),
        "rose": float((ahead[same] > 0).mean()),
        "rose_any_day": float((ahead[known] > 0).mean()),
        "t": float(difference / error) if error > 0 else 0.0,
    }


def _behaviours(data: MethodInput, raw: pd.DataFrame, ranks: pd.DataFrame) -> list[dict]:
    close = np.asarray(data.close, dtype=float)
    ret = np.diff(np.log(close))
    usual = float(np.std(ret[-252:], ddof=1))
    volume = np.array([np.nan if v is None else float(v) for v in data.volume], dtype=float)
    traded = "buying" in raw
    now, rank = raw.iloc[-1], ranks.iloc[-1]
    month = pd.Series(np.log(close)).diff(21)
    month_rank = float(_rank(month).iloc[-1])
    out: list[dict] = []

    def add(key, name, present, measured, rule, meaning):
        out.append(
            {"key": key, "name": name, "present": bool(present), "measured": measured,
             "rule": rule, "meaning": meaning}
        )

    if usual > 0:
        units = ret[-5:] / usual
        worst = int(np.argmin(units))
        busy = (
            volume[-5:][worst] / np.nanmedian(volume[-63:]) if traded else float("nan")
        )
        fell = units[worst] <= -2.0
        add(
            "panic_selling", "Panic selling", fell and (not traded or busy >= 1.5),
            f"worst of the last 5 days: {units[worst]:+.1f} usual daily moves"
            + (f" on {busy:.1f}x normal volume" if traded else ""),
            "a fall of 2 usual daily moves" + (" on 1.5x normal volume" if traded else ""),
            "People selling to stop the pain, not because they worked out a value.",
        )
        biggest = float(np.max(ret[-21:]) / usual)
        add(
            "lottery", "Lottery buying", biggest >= 4.0,
            f"biggest rise in a month: {biggest:.1f} usual daily moves",
            "one day up 4 usual daily moves",
            "A spectacular day draws buyers hoping for another one.",
        )
    add(
        "chasing", "Chasing (fear of missing out)", month_rank >= 95,
        f"the past month's gain beats {month_rank:.0f}% of the past three years",
        "a monthly gain in the top 5%",
        "Buying because it has gone up.",
    )
    profit = float(now["in_profit"])
    add(
        "winners_selling", "Holders sitting on gains", profit >= 90,
        f"{profit:.0f}% of the past year's buyers are in profit", "90% or more in profit",
        "Most people sell winners too early, which slows a rise down.",
    )
    add(
        "trapped_holders", "Holders trapped in losses", profit <= 10,
        f"{profit:.0f}% of the past year's buyers are in profit", "10% or fewer in profit",
        "People waiting to get out at the price they paid sell into every rise.",
    )
    high, low = float(np.max(close[-252:])), float(np.min(close[-252:]))
    from_high, from_low = close[-1] / high - 1, close[-1] / low - 1
    near, level = (
        ("high", from_high) if -from_high <= from_low else ("low", from_low)
    )
    add(
        "anchoring", f"Anchored to the one-year {near}", abs(level) <= 0.02,
        f"{abs(level):.1%} from the one-year {near}", "within 2% of it",
        "Crowds treat old extremes as if they were real limits.",
    )
    if "fear_index" in raw and not math.isnan(rank["fear_index"]):
        add(
            "complacency", "Complacency", rank["fear_index"] >= 90 and rank["calm"] >= 75,
            f"protection is cheaper than on {rank['fear_index']:.0f}% of days",
            "protection in its cheapest 10% while prices are calm",
            "Nobody is paying for protection, so a shock would find everyone exposed.",
        )
    if "positioning" in raw and not math.isnan(rank.get("positioning", math.nan)):
        crowd = rank["positioning"]
        add(
            "crowded_trade", "Crowded trade", crowd >= 95 or crowd <= 5,
            f"speculators are more {'bullish' if crowd >= 50 else 'bearish'} than in "
            f"{max(crowd, 100 - crowd):.0f}% of the past three years",
            "the most one-sided 5% either way",
            "When everyone is on one side there is nobody left to join, only to leave.",
        )
    if "days_to_cover" in raw and not math.isnan(now.get("days_to_cover", math.nan)):
        cover = float(now["days_to_cover"])
        add(
            "squeeze_risk", "Short-squeeze risk", cover >= 5 and rank["days_to_cover"] <= 10,
            f"short sellers need {cover:.1f} days of trading to get out",
            "5 days or more, and among this share's highest",
            "If the price jumps, short sellers must all buy at once.",
        )
    return out


@lru_cache(maxsize=1)
def load_record() -> dict:
    return json.loads(RECORD_PATH.read_text())


@register_method(
    MethodSpec(
        key="crowd_psychology",
        version="1.0.0",
        family="psychology",
        display_name="Crowd psychology",
        description=(
            "Fear and greed against the market's own past three years, and which known "
            "crowd behaviours are present today."
        ),
        purpose="Say what mood a market is in, how unusual that is, and what the crowd is doing.",
        required_inputs=("close",),
        min_observations=MIN_BARS,
        output_schema={
            "score": "number", "label": "string", "week_ago": "number", "agreement": "number",
            "gauges": "list", "behaviours": "list", "followed": "list",
        },
        missing_data_policy=(
            "A gauge without data is left out and does not vote. With fewer than three kinds "
            "of gauge no score is given."
        ),
        limitations=(
            "Mood describes the present. It did not predict direction in testing.",
            "Percentiles compare with this market's own past three years, not with others.",
            "The buyers-in-profit share assumes everyone who bought in the past year still holds.",
        ),
        references=(
            "Shefrin and Statman (1985), the disposition effect",
            "George and Hwang (2004), the 52-week high",
            "Bali, Cakici and Whitelaw (2011), lottery demand",
            "Benjamini and Hochberg (1995), false discovery rate",
        ),
        cost_class="moderate",
    )
)
def _crowd_psychology(data: MethodInput, params: dict[str, Any]) -> dict[str, Any]:
    raw = measure(data)
    ranks = mood_history(raw)
    last = ranks.iloc[-1]
    score = float(last["score"])
    if math.isnan(score):
        from app.core.errors import InsufficientDataError

        raise InsufficientDataError("too few kinds of gauge have enough history for a mood")
    label = label_of(score)
    names = [n for n in raw if not math.isnan(last[n])]
    votes = last[names]
    groups = votes.groupby(lambda n: GAUGES[n][0]).mean()
    leaning = np.sign(groups - 50)
    log_price = np.log(np.asarray(data.close, dtype=float))
    history = ranks["score"].to_numpy()
    followed = [what_followed(log_price, history, label, bars) for bars in HORIZONS]
    return {
        "score": round(score, 1),
        "label": label,
        "week_ago": None if math.isnan(history[-6]) else round(float(history[-6]), 1),
        # Share of the groups on the side the average is on.
        "agreement": round(float((leaning == np.sign(last["average"] - 50)).mean()), 2),
        "gauges": [
            {
                "key": n,
                "name": GAUGES[n][2],
                "kind": GAUGES[n][0],
                "value": round(float(raw[n].iloc[-1]), 4),
                "greed": round(float(last[n]), 1),
            }
            for n in names
        ],
        "behaviours": _behaviours(data, raw, ranks),
        "followed": [f for f in followed if f is not None],
    }
