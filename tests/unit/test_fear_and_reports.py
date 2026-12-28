"""The two upgrades to the range: only what was known, only where it passed."""

from __future__ import annotations

import copy
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from app.core.timeutil import UTC
from app.forecasting.master import engine
from app.forecasting.master.engine import MASTER, earned
from app.forecasting.master.fear import as_known, fear_features, fear_index
from app.forecasting.master.markets import Market
from app.forecasting.master.model import load_weights
from app.forecasting.master.reports import (
    Filing,
    ReportHistory,
    ReportOutlook,
    reaction_rows,
    report_times,
    widen,
)
from tests.unit.test_master import context, simulate


def moment(text):
    return dt.datetime.fromisoformat(text).replace(tzinfo=UTC)


class TestFear:
    def test_every_market_gets_the_index_that_speaks_for_it(self):
        assert fear_index(Market.STOCK, "AAPL", "USD") == "VIX"
        assert fear_index(Market.STOCK, "RELIANCE", "INR") == "INDIAVIX"
        assert fear_index(Market.COMMODITY, "WTI", "USD") == "OVX"
        assert fear_index(Market.STOCK, "SAP", "EUR") is None
        assert fear_index(Market.CRYPTO, "BTC-USD", "USD") is None

    def test_a_reading_is_never_from_the_future_nor_from_long_ago(self):
        days = pd.bdate_range("2024-01-01", periods=300)
        features = fear_features(pd.Series(np.linspace(12, 30, 300), index=days))
        asked = pd.DatetimeIndex(
            [days[200] + pd.Timedelta(hours=1), days[-1] + pd.Timedelta(days=8),
             days[0] - pd.Timedelta(days=1)]
        )
        known = as_known(features, asked)
        assert known.iloc[0].tolist() == features.loc[days[200]].tolist()
        assert known.iloc[1:].isna().all().all()

    def test_it_changes_only_the_horizons_that_passed(self):
        close = simulate(900, seed=20)
        for horizon in MASTER.spec.supported_horizons:
            passed = earned(
                load_weights()["markets"]["index"][horizon]["fear"]["evidence"], "sharper"
            )
            plain = context(close, Market.INDEX)
            sigmas = []
            for level in (-0.8, 0.8):
                ctx = copy.deepcopy(plain)
                ctx.extras["fear"] = {"fear_level": level, "fear_change": 0.0}
                reading = MASTER.read(ctx, horizon)
                assert reading.upgrade == ("fear" if passed else "")
                sigmas.append(reading.sigma)
            if passed:
                assert sigmas[1] > sigmas[0], "more fear, wider range"
            else:
                assert sigmas == [MASTER.read(plain, horizon).sigma] * 2
        assert earned(load_weights()["markets"]["index"]["1d"]["fear"]["evidence"], "sharper")


class TestReportDates:
    def test_a_delivery_count_filed_like_results_is_not_a_report(self):
        found = report_times([
            Filing("8-K", "2.02,9.01", moment("2024-04-02T13:00")),  # Deliveries.
            Filing("8-K", "2.02,9.01", moment("2024-04-23T20:10")),  # Results.
            Filing("10-Q", "", moment("2024-04-24T12:00")),
            Filing("8-K", "5.02", moment("2024-05-01T12:00")),
        ])
        assert found == [moment("2024-04-23T20:10")]

    def test_after_the_close_means_the_next_session(self):
        days = [d.date() for d in pd.bdate_range("2024-04-22", periods=5)]
        evening, morning = moment("2024-04-23T20:10"), moment("2024-04-23T11:00")
        assert reaction_rows(days, [evening]).tolist() == [2]
        assert reaction_rows(days, [morning]).tolist() == [1]


def company(reports_move=0.08, seed=21, n=1200, every=63):
    """A share that moves ``reports_move`` on every report and 1% on other days."""
    rng = np.random.default_rng(seed)
    step = 0.01 * rng.standard_normal(n)
    rows = np.arange(every, n, every)
    step[rows] = reports_move * rng.choice([-1, 1], len(rows))
    close = 100 * np.exp(np.cumsum(step))
    return close, close * 1.004, close * 0.996, rows


class TestReportHistory:
    def test_the_multiplier_uses_only_reports_already_seen(self):
        close, _, _, rows = company()
        full = ReportHistory(close, rows)
        for row in (rows[4] - 1, rows[4], rows[10] + 5):
            cut = ReportHistory(close[: row + 1], rows[rows <= row])
            assert full.multiplier(row) == cut.multiplier(row)

    def test_a_jumpy_company_gets_a_bigger_multiplier_than_a_dull_one(self):
        jumpy, dull = (
            ReportHistory(c, r).multiplier(len(c) - 1)
            for c, _, _, r in (company(0.08), company(0.01))
        )
        assert jumpy > 20 > 5 > dull

    def test_report_days_look_ordinary_once_scaled(self):
        close, high, low, rows = company()
        path, *_ = ReportHistory(close, rows).ordinary(high, low, close)
        moves = np.abs(np.diff(np.log(path)))
        assert np.abs(np.diff(np.log(close)))[rows - 1].mean() > 0.07
        assert moves[rows[8:] - 1].mean() < 0.025

    def test_variance_adds_up(self):
        sigma = widen(np.array([0.02]), 5, np.array([1.0]), np.array([9.0]))
        assert sigma[0] == pytest.approx(0.02 * np.sqrt((4 + 9) / 5))
        assert widen(np.array([0.02]), 5, np.array([0.0]), np.array([9.0]))[0] == 0.02


class TestReportsInTheForecast:
    def reading(self, horizon, announced_in, market=Market.STOCK):
        close, high, low, rows = company()
        ctx = context(close, market, high, low)
        ctx.extras["reports"] = ReportOutlook(ReportHistory(close, rows), announced_in)
        return MASTER.read(ctx, horizon)

    def test_results_tomorrow_widen_tomorrow(self):
        far, near = self.reading("1d", 30), self.reading("1d", 1)
        assert near.sigma > 2.5 * far.sigma
        assert (near.upgrade, near.report_inside, far.report_inside) == ("reports", True, False)
        exam = load_weights()["reports"]["1d"]["announced"]["exam"]
        assert near.held == exam["report_inside_80"]
        assert far.held == exam["inside_80"]

    def test_a_week_with_results_is_flagged_but_not_adjusted(self):
        """The adjustment missed its second test at this horizon: it may only be mentioned."""
        assert not earned(load_weights()["reports"]["5d"]["announced"], "sharper")
        with_results, without = self.reading("5d", 3), self.reading("5d", 30)
        assert with_results.sigma == without.sigma
        assert with_results.wider_sigma > 1.3 * with_results.sigma
        assert without.wider_sigma is None

    def test_no_date_changes_nothing(self):
        close, high, low, _ = company()
        assert self.reading("1d", None).sigma == MASTER.read(
            context(close, Market.STOCK, high, low), "1d"
        ).sigma

    def test_an_upgrade_that_fails_its_test_is_never_used(self, monkeypatch):
        weights = copy.deepcopy(load_weights())
        weights["reports"]["1d"]["announced"]["exam"]["sharper_t"] = 1.9
        monkeypatch.setattr(engine, "load_weights", lambda: weights)
        assert self.reading("1d", 1).upgrade != "reports"
