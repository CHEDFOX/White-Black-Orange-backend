"""The master predictor: no look-ahead, no invented skill, honest wording."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from app.core.errors import InsufficientDataError
from app.core.timeutil import UTC
from app.forecasting.base import ForecastContext, get_model
from app.forecasting.master import training as t
from app.forecasting.master.engine import MASTER, earned
from app.forecasting.master.features import compute
from app.forecasting.master.markets import PROFILES, Drift, Market, market_of
from app.forecasting.master.model import LEVELS, load_weights


def simulate(n, *, seed, clustered=True, daily=0.01):
    """Prices whose volatility comes in waves, or does not, with no direction."""
    rng = np.random.default_rng(seed)
    log_vol = np.zeros(n)
    if clustered:
        for i in range(1, n):
            log_vol[i] = 0.97 * log_vol[i - 1] + 0.15 * rng.standard_normal()
    returns = daily * np.exp(log_vol) * rng.standard_normal(n)
    return 100 * np.exp(np.cumsum(returns))


def write_series(folder, market, symbol, close, start="2016-01-01"):
    dates = pd.bdate_range(start, periods=len(close))
    pd.DataFrame({"date": dates, "close": close}).to_csv(
        folder / f"{market}__{symbol}.csv", index=False
    )


def context(close, market=Market.STOCK, high=(), low=()):
    start = dt.datetime(2015, 1, 1, tzinfo=UTC)
    stamps = tuple(start + dt.timedelta(days=i) for i in range(len(close)))
    return ForecastContext(
        timestamps=stamps, close=tuple(map(float, close)), high=tuple(high), low=tuple(low),
        information_cutoff=stamps[-1], extras={"market": market},
    )


class TestNoLookAhead:
    def test_a_feature_never_changes_when_later_prices_arrive(self):
        close = simulate(900, seed=1)
        high, low = close * 1.01, close * 0.99
        full = compute(close, high, low)
        for cut in (400, 650, 899):
            early = compute(close[:cut], high[:cut], low[:cut])
            pd.testing.assert_series_equal(early.iloc[-1], full.iloc[cut - 1])

    def test_a_year_is_predicted_without_anything_that_came_after(self, tmp_path):
        """Rewrite the second half of 2020: the first half's forecasts must not move."""
        scores = []
        for shock in (1.0, 3.0):
            folder = tmp_path / str(shock)
            folder.mkdir()
            for i in range(4):
                close = simulate(1400, seed=i)
                dates = pd.bdate_range("2016-01-01", periods=1400)
                late = dates >= "2020-07-01"
                close[late] = close[late] * np.linspace(1, shock, late.sum())
                write_series(folder, Market.FOREX, f"S{i}", close)
            panel = t.load_panel(folder)
            scored = t.walk_forward(panel, Market.FOREX, "5d", first=2020, last=2020)
            scores.append(scored[scored["date"] < "2020-06-15"].reset_index(drop=True))
        assert len(scores[0]) > 50
        pd.testing.assert_frame_equal(scores[0], scores[1])


class TestSkillIsMeasuredNotAssumed:
    @pytest.fixture(scope="class")
    @classmethod
    def scored(cls, tmp_path_factory):
        out = {}
        for clustered in (True, False):
            folder = tmp_path_factory.mktemp(f"c{clustered}")
            for i in range(10):
                write_series(
                    folder, Market.FOREX, f"S{i}", simulate(1800, seed=i, clustered=clustered)
                )
            panel = t.load_panel(folder)
            out[clustered] = t.evidence(
                t.walk_forward(panel, Market.FOREX, "1d", first=2019, last=2022), 1
            )
        return out

    def test_it_finds_volatility_waves_when_they_exist(self, scored):
        assert scored[True]["skill"] > 0.01
        assert scored[True]["skill_t"] > 3

    def test_it_reports_nothing_when_there_is_nothing(self, scored):
        assert abs(scored[False]["skill"]) < 0.01

    @pytest.mark.parametrize("clustered", [True, False])
    def test_its_ranges_hold_as_often_as_they_claim(self, scored, clustered):
        assert scored[clustered]["inside_80"] == pytest.approx(0.80, abs=0.03)
        assert scored[clustered]["inside_90"] == pytest.approx(0.90, abs=0.03)

    def test_a_skill_must_pass_both_tests(self):
        good = {"skill": 0.02, "skill_t": 5.0, "direction_skill": 0.02, "direction_t": 5.0}
        faded = good | {"skill": 0.01, "skill_t": 1.4}
        harmful = good | {"skill": -0.01, "skill_t": 4.0}
        assert earned({"before": good, "exam": good}, "skill")
        assert not earned({"before": good, "exam": faded}, "skill")
        assert not earned({"before": faded, "exam": good}, "skill")
        assert not earned({"before": good, "exam": harmful}, "skill")


class TestShippedWeights:
    def test_every_market_and_horizon_has_a_fit_and_both_records(self):
        markets = load_weights()["markets"]
        assert set(markets) == {str(m) for m in PROFILES}
        for entries in markets.values():
            assert set(entries) == set(MASTER.spec.supported_horizons)
            for entry in entries.values():
                shape = entry["fit"]["shape"]
                assert len(shape) == len(LEVELS)
                assert shape == sorted(shape)
                assert entry["evidence"]["before"]["forecasts"] > 1000
                assert entry["evidence"]["exam"]["from"] >= "2024-01-01"

    def test_direction_is_only_called_where_it_was_earned(self):
        """A steep fall makes every model want to lean; most must still stay silent."""
        close = np.append(simulate(1500, seed=3), 0)
        close[-1] = close[-2] * 0.9
        for market in PROFILES:
            for horizon in MASTER.spec.supported_horizons:
                reading = MASTER.read(context(close, market), horizon)
                if reading.call != "none":
                    assert reading.direction_earned
                    assert PROFILES[market].drift != Drift.NONE


class TestForecast:
    @pytest.mark.parametrize("market", list(PROFILES))
    @pytest.mark.parametrize("horizon", MASTER.spec.supported_horizons)
    def test_every_market_gives_a_valid_distribution(self, market, horizon):
        out = get_model("master").forecast(context(simulate(800, seed=4), market), horizon)
        out.validate()
        assert out.quantiles[0.05] < 0 < out.quantiles[0.95]
        if PROFILES[market].drift != Drift.MEAN_REVERSION:
            assert 0.4 < out.prob_positive < 0.7, "nothing here justifies a strong lean"

    def test_the_range_widens_after_a_wild_week(self):
        calm = simulate(800, seed=5, clustered=False)
        wild = calm.copy()
        wild[-5:] *= np.array([1.06, 0.95, 1.07, 0.94, 1.06])
        widths = [
            MASTER.read(context(c), "5d").sigma for c in (calm, wild)
        ]
        assert widths[1] > 1.3 * widths[0]

    def test_odds_of_a_level_agree_with_the_range(self):
        reading = MASTER.read(context(simulate(800, seed=6), Market.CRYPTO), "5d")
        q = reading.quantiles()
        assert reading.chance_above(q[0.90]) == pytest.approx(0.10, abs=0.005)
        assert reading.chance_above(q[0.10]) == pytest.approx(0.90, abs=0.005)
        assert reading.chance_up == pytest.approx(0.5, abs=0.02)

    def test_one_price_a_day_is_a_missing_range_not_a_quiet_day(self):
        close = tuple(simulate(800, seed=7))
        with_flat_bars = MASTER.read(context(close, high=close, low=close), "1d")
        without = MASTER.read(context(close), "1d")
        assert with_flat_bars.sigma == without.sigma

    def test_too_little_history_is_refused(self):
        with pytest.raises(InsufficientDataError, match="needs 260 observations"):
            MASTER.read(context(simulate(100, seed=8)), "1d")

    def test_a_pegged_price_is_refused(self):
        with pytest.raises(InsufficientDataError, match="barely moved"):
            MASTER.read(context([1.0] * 400, Market.FOREX), "1d")

    def test_a_weekend_market_resolves_in_calendar_days(self):
        ctx = context(simulate(400, seed=9), Market.CRYPTO)
        ctx.trading_days_per_year = 365
        assert MASTER.resolves_at(ctx, "1mo") - ctx.timestamps[-1] == dt.timedelta(days=22)


@pytest.mark.parametrize(
    ("kind", "symbol", "market"),
    [
        ("equity", "AAPL", Market.STOCK), ("reit", "O", Market.STOCK),
        ("etf", "VTI", Market.INDEX), ("index", "SPX", Market.INDEX),
        ("index", "VIX", Market.VOLATILITY), ("equity", "VIX", Market.STOCK),
        ("crypto", "BTC-USD", Market.CRYPTO), ("currency", "USDINR", Market.FOREX),
        ("currency", "XAUUSD", Market.COMMODITY), ("commodity", "BRENT", Market.COMMODITY),
        ("option", "X", Market.OTHER),
    ],
)
def test_instruments_land_in_the_right_market(kind, symbol, market):
    assert market_of(kind, symbol) is market


def test_scores_match_the_reference_implementation():
    from app.forecasting.base import DEFAULT_QUANTILES
    from app.forecasting.evaluation import crps_from_quantiles

    values = np.array([[-0.05, -0.03, -0.01, 0.0, 0.012, 0.03, 0.055]])
    for outcome in (-0.2, -0.02, 0.0, 0.04):
        expected = crps_from_quantiles(
            dict(zip(DEFAULT_QUANTILES, values[0], strict=True)), outcome
        )
        assert t.crps(values, np.array([outcome]))[0] == pytest.approx(expected)
        assert math.isfinite(expected)
