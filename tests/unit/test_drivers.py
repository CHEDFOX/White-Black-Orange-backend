"""What a market depends on: planted links are found, luck is not."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from app.analysis.drivers import MIN_WEEKS, WEEK, false_discovery, r_squared, shapley_shares
from app.analysis.registry import MethodInput, run_method
from app.core.errors import InsufficientDataError
from app.core.timeutil import UTC

BARS = 1301


def paths(seed, count, n=BARS):
    rng = np.random.default_rng(seed)
    return np.cumsum(0.01 * rng.standard_normal((count, n)), axis=1)


def run(log_price, rates=(), **drivers):
    start = dt.datetime(2015, 1, 1, tzinfo=UTC)
    data = MethodInput(
        timestamps=tuple(start + dt.timedelta(days=i) for i in range(len(log_price))),
        close=tuple(np.exp(log_price)),
        series={k: tuple(v) for k, v in drivers.items()},
    )
    return run_method("market_drivers", data, {"rates": list(rates)}).values


def test_planted_sensitivities_come_back_inside_their_range():
    market, rate, own = paths(1, 3)
    points = 4 + 5 * rate  # 0.05 points a day.
    values = run(1.5 * market - 0.2 * 5 * rate + own * 0.5, rates=["rate"],
                 market=np.exp(market), rate=points)
    found = {d["name"]: d for d in values["drivers"]}
    assert found["market"]["low"] < 1.5 < found["market"]["high"]
    # 0.2 log per point is 2 percent per 0.1 points.
    assert found["rate"]["low"] < -2.0 < found["rate"]["high"]
    assert found["rate"]["unit"] == "0.1 points"
    assert found["market"]["real"] and found["rate"]["real"]
    assert values["explained"] == pytest.approx(sum(d["share"] for d in values["drivers"]), abs=1e-3)
    assert values["explained"] + values["own"] == pytest.approx(1, abs=1e-3)


def test_unrelated_markets_are_seldom_called_a_driver():
    """5 drivers in 60 worlds: the correction is per world, so about 3 worlds may slip."""
    worlds = 0
    for seed in range(60):
        price, *others = paths(1000 + seed, 6)
        values = run(price, **{f"d{i}": np.exp(o) for i, o in enumerate(others)})
        worlds += any(d["real"] for d in values["drivers"])
    assert worlds <= 7


def test_last_month_adds_up_to_the_real_change():
    market, own = paths(2, 2)
    log_price = 2 * market + own
    values = run(log_price, market=np.exp(market))
    month = values["last_month"]
    assert month["moved"] == pytest.approx(
        100 * np.expm1(log_price[-1] - log_price[-1 - 4 * WEEK]), abs=0.01
    )
    assert month["from"]["market"] + month["own"] == pytest.approx(month["moved"], abs=0.02)


def test_a_driver_that_moves_first_is_reported():
    lead, own = paths(3, 2, BARS + WEEK)
    values = run(lead[:-WEEK] + 0.3 * own[WEEK:], lead=np.exp(lead[WEEK:]))
    assert [d["name"] for d in values["leading"]] == ["lead"]


def test_a_driver_with_a_short_history_is_left_out_by_name():
    market, young, own = paths(4, 3)
    young = np.exp(young)
    young[: int(BARS * 0.7)] = np.nan
    values = run(market + own, market=np.exp(market), young=young)
    assert values["left_out"] == ["young"]
    assert [d["name"] for d in values["drivers"]] == ["market"]


def test_too_few_weeks_is_refused():
    market, own = paths(5, 2, MIN_WEEKS * WEEK - 10)
    with pytest.raises(InsufficientDataError):
        run(market + own, market=np.exp(market))


class TestShares:
    def test_twins_share_equally_and_all_adds_up(self):
        rng = np.random.default_rng(6)
        base = rng.standard_normal(400)
        x = np.column_stack([base, base, rng.standard_normal(400)])
        y = base + 0.5 * x[:, 2] + rng.standard_normal(400)
        shares = shapley_shares(x, y)
        assert shares[0] == pytest.approx(shares[1])
        assert shares.sum() == pytest.approx(r_squared(x, y))

    def test_two_columns_match_the_definition(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((300, 2))
        x[:, 1] += x[:, 0]
        y = x @ [1.0, 0.5] + rng.standard_normal(300)
        first, second, both = r_squared(x[:, :1], y), r_squared(x[:, 1:], y), r_squared(x, y)
        assert shapley_shares(x, y)[0] == pytest.approx((first + both - second) / 2)


def test_false_discovery_matches_a_worked_example():
    adjusted = false_discovery(np.array([0.01, 0.04, 0.03, 0.005]))
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02])
