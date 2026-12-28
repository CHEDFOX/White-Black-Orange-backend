"""Crowd mood: ranks that see only the past, votes that cannot be stuffed."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from app.analysis.psychology import (
    GAUGES,
    INPUT_SERIES,
    MIN_BARS,
    holders_in_profit,
    label_of,
    load_record,
    measure,
    mood_history,
    what_followed,
)
from app.analysis.registry import MethodInput, run_method
from app.core.errors import InsufficientDataError
from app.core.timeutil import UTC


def data(close, *, volume=None, **series):
    start = dt.datetime(2015, 1, 1, tzinfo=UTC)
    return MethodInput(
        timestamps=tuple(start + dt.timedelta(days=i) for i in range(len(close))),
        close=tuple(map(float, close)),
        volume=tuple(volume) if volume is not None else (None,) * len(close),
        series={k: tuple(v) for k, v in series.items()},
    )


def walk(n, seed, drift=0.0):
    return 100 * np.exp(np.cumsum(drift + 0.01 * np.random.default_rng(seed).standard_normal(n)))


def mood(*args, **kwargs):
    return run_method("crowd_psychology", data(*args, **kwargs)).values


def behaviour(values, key):
    return next(b for b in values["behaviours"] if b["key"] == key)


def test_a_score_never_changes_when_later_days_arrive():
    close, fear = walk(1500, 1), 20 + np.cumsum(np.random.default_rng(2).standard_normal(1500)) / 9
    full = mood_history(measure(data(close, fear_index=fear)))["score"]
    for cut in (900, 1200):
        early = mood_history(measure(data(close[:cut], fear_index=fear[:cut])))["score"]
        pd.testing.assert_series_equal(early, full.iloc[:cut])


def test_a_crash_reads_as_fear_and_a_run_up_as_greed():
    base = walk(1000, 3)
    down = np.r_[base, base[-1] * np.exp(np.cumsum(np.full(15, -0.03)))]
    up = np.r_[base, base[-1] * np.exp(np.cumsum(np.full(60, 0.004)))]
    assert mood(down)["label"] == "extreme fear"
    assert mood(up)["score"] > 70


def test_a_score_of_ten_means_one_day_in_ten():
    """Whatever the market, the score is spread evenly over its own past."""
    score = mood_history(measure(data(walk(6000, 4))))["score"].dropna()
    for level in (10, 30, 70, 90):
        assert (score <= level).mean() == pytest.approx(level / 100, abs=0.06)


def test_gauges_that_say_the_same_share_one_vote():
    raw = measure(data(walk(1200, 5), fear_index=20 + np.random.default_rng(6).random(1200)))
    ranks = mood_history(raw)
    groups = ranks[list(raw)].T.groupby(lambda n: GAUGES[n][0]).mean().T
    assert set(groups) == {"price", "holders", "movement", "options"}
    assert ranks["average"].iloc[-1] == pytest.approx(groups.iloc[-1].mean())


def test_a_gauge_without_data_does_not_vote():
    close = walk(1200, 7)
    empty = {name: np.full(1200, np.nan) for name in INPUT_SERIES}
    assert mood(close, **empty) == mood(close)
    assert {g["key"] for g in mood(close)["gauges"]} == {"trend", "near_high", "in_profit", "calm"}


def test_too_little_history_gives_no_score():
    with pytest.raises(InsufficientDataError):
        mood(walk(MIN_BARS - 1, 8))


def test_labels_change_at_their_bounds():
    assert [label_of(s) for s in (0, 10, 10.1, 30, 50, 70.1, 90.1, 100)] == [
        "extreme fear", "extreme fear", "fear", "fear", "neutral", "greed", "extreme greed",
        "extreme greed",
    ]


def test_share_of_buyers_in_profit_is_weighted_by_volume():
    share = holders_in_profit(np.array([10.0, 20.0, 15.0]), np.array([1.0, 2.0, 1.0]), window=3)
    assert np.isnan(share[:2]).all()
    assert share[2] == pytest.approx(25.0)  # Only the unit bought at 10 is ahead.


class TestBehaviours:
    def test_panic_needs_the_fall_and_the_volume(self):
        close = walk(800, 9)
        close[-1] = close[-2] * 0.95
        quiet, busy = np.full(800, 1e6), np.full(800, 1e6)
        busy[-1] = 3e6
        assert behaviour(mood(close, volume=busy), "panic_selling")["present"]
        assert not behaviour(mood(close, volume=quiet), "panic_selling")["present"]

    def test_a_crowded_trade_is_one_sided_either_way(self):
        close, held = walk(1000, 10), np.random.default_rng(11).normal(0, 1, 1000)
        for last, crowded, side in ((9.0, True, "bullish"), (-9.0, True, "bearish"),
                                    (0.0, False, "")):
            held[-1] = last
            found = behaviour(mood(close, positioning=held), "crowded_trade")
            assert found["present"] is crowded
            assert side in found["measured"]

    def test_a_steady_rise_leaves_everyone_in_profit(self):
        values = mood(100 * np.exp(np.arange(800) * 0.002))
        assert behaviour(values, "winners_selling")["present"]
        assert not behaviour(values, "trapped_holders")["present"]


class TestWhatFollowed:
    def test_a_random_walk_rarely_looks_like_a_signal(self):
        """Overlapping outcomes would fake significance; blocks must not."""
        loud = 0
        for seed in range(60):
            close = walk(1500, 100 + seed)
            score = mood_history(measure(data(close)))["score"].to_numpy()
            found = what_followed(np.log(close), score, "fear", 21)
            loud += found is not None and abs(found["t"]) > 2.5
        assert loud <= 6

    def test_a_real_effect_is_found(self):
        rng = np.random.default_rng(12)
        score = np.repeat(rng.choice([5.0, 50.0], 300), 10)
        step = np.where(np.roll(score, 1) == 5.0, 0.004, 0.0)
        log = np.cumsum(step + 0.01 * rng.standard_normal(3000))
        found = what_followed(log, score, "extreme fear", 5)
        assert found["t"] > 3
        assert found["average_after"] > found["average_any_day"]


def test_the_stored_test_says_mood_is_not_a_signal():
    tests = load_record()["tests"]
    assert {t["market"] for t in tests} == {"stock", "index", "crypto", "forex", "commodity"}
    assert not any(t["passed"] for t in tests)
