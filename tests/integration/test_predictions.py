"""Ask for a symbol, get a prediction: loading, refreshing, storing, scoring."""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.deps import get_db
from app.core.errors import ProviderUnavailableError
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import AdjustmentBasis
from app.db.models.market_data import PriceBar
from app.db.models.research import Forecast
from app.main import app
from app.providers.open_data import BinanceProvider, Row, _number
from app.services import onboarding

pytestmark = pytest.mark.database


class FakeBinance(BinanceProvider):
    """The real adapter over a made-up coin; ``until`` is its newest finished day."""

    def __init__(self):
        super().__init__()
        self.until = now_utc().date() - dt.timedelta(days=1)
        self.calls = 0
        self.down = False
        self.scale = 1.0
        rng = np.random.default_rng(11)
        self.path = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(700)))
        self.origin = self.until - dt.timedelta(days=699)

    def resolve_instrument(self, symbol, *, exchange_hint=None):
        if self.coin(symbol) != "TOY":
            return None
        from app.providers.base import ProviderInstrument

        return ProviderInstrument(
            provider_symbol="TOYUSDT", symbol="TOY-USD", name="Toy coin",
            exchange_code="BINANCE", currency="USD", instrument_type="crypto", timezone="UTC",
        )

    def reaches(self, symbol, day):
        return self.origin <= day

    def _rows(self, symbol, start, end):
        self.calls += 1
        if self.down:
            raise ProviderUnavailableError("binance is not answering")
        out = []
        for i, price in enumerate(self.path):
            day = self.origin + dt.timedelta(days=i)
            if start <= day <= min(end, self.until):
                close = _number(f"{price * self.scale:.4f}")
                out.append(Row(day, close, close * 2, close / 2, close))
        return out


@pytest.fixture
def feed(monkeypatch):
    provider = FakeBinance()
    monkeypatch.setattr(onboarding, "active_provider_keys", lambda: ["binance"])
    monkeypatch.setattr(onboarding, "get_provider", lambda key: provider)
    return provider


@pytest.fixture
def client(db):
    app.dependency_overrides[get_db] = lambda: db
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, **body):
    return client.post("/api/v1/predictions", json={"symbol": "TOY-USD", **body})


def bar_count(db, basis=AdjustmentBasis.TOTAL_RETURN):
    return db.execute(
        select(func.count()).select_from(PriceBar).where(
            PriceBar.adjustment_basis == basis, PriceBar.superseded_at.is_(None)
        )
    ).scalar_one()


def test_an_unknown_symbol_is_loaded_and_predicted_in_one_call(client, db, feed):
    reply = ask(client, above=1e6)
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["market"] == "crypto"
    assert body["price_date"] == feed.until.isoformat()
    assert [h["horizon"] for h in body["horizons"]] == ["1d", "5d", "1mo", "3mo"]
    for h in body["horizons"]:
        assert h["low"] < body["price"] < h["high"]
        assert h["direction"] == "none"
        assert "8 times in 10" in h["text"]
        assert "1% or less" in h["text"]
    # Every calendar day counts for a coin.
    assert body["horizons"][1]["target_date"] == (feed.until + dt.timedelta(days=5)).isoformat()
    assert bar_count(db) == bar_count(db, AdjustmentBasis.RAW) == 700
    assert db.execute(select(func.count()).select_from(Forecast)).scalar_one() == 4


def test_asking_twice_adds_nothing(client, db, feed):
    first = ask(client).json()
    calls = feed.calls
    second = ask(client).json()
    assert feed.calls == calls, "prices were already current"
    assert [h["forecast_id"] for h in first["horizons"]] == [
        h["forecast_id"] for h in second["horizons"]
    ]


def test_a_new_day_is_fetched_when_asked(client, db, feed):
    feed.until -= dt.timedelta(days=1)
    before = ask(client).json()
    feed.until += dt.timedelta(days=1)
    assert ask(client).json()["price_date"] == before["price_date"], "asked again too soon"
    from app.db.models.instrument import InstrumentCoverage

    for row in db.execute(select(InstrumentCoverage)).scalars():
        row.last_refreshed_at = now_utc() - dt.timedelta(hours=1)
    db.flush()
    assert ask(client).json()["price_date"] == feed.until.isoformat()


def test_a_dead_source_still_gets_an_answer_and_a_warning(client, db, feed, monkeypatch):
    feed.until -= dt.timedelta(days=1)
    ask(client)
    monkeypatch.setattr(onboarding, "RETRY_AFTER", dt.timedelta(0))
    feed.down = True
    reply = ask(client)
    assert reply.status_code == 200
    assert "could not be fetched" in reply.json()["warnings"][0]


def test_an_adjusted_series_is_reloaded_whole_after_a_split(client, db, feed, monkeypatch):
    """A 2:1 split halves every past adjusted price, not only the refreshed week."""
    feed.until -= dt.timedelta(days=1)
    ask(client)
    monkeypatch.setattr(onboarding, "RETRY_AFTER", dt.timedelta(0))
    feed.until += dt.timedelta(days=1)
    feed.scale = 0.5
    assert ask(client).status_code == 200
    closes = db.execute(
        select(PriceBar.close)
        .where(
            PriceBar.adjustment_basis == AdjustmentBasis.TOTAL_RETURN,
            PriceBar.superseded_at.is_(None),
        )
        .order_by(PriceBar.event_time)
    ).scalars().all()
    assert len(closes) == 700
    moves = np.abs(np.diff(np.log([float(c) for c in closes])))
    assert moves.max() < 0.2, "a false jump was left inside the history"


def test_what_does_not_exist_is_a_clear_404(client, db, feed):
    reply = client.post("/api/v1/predictions", json={"symbol": "NOPE", "market": "crypto"})
    assert reply.status_code == 404
    assert "no source has 'NOPE'" in reply.json()["message"]


def test_reading_stores_nothing(client, db, feed):
    ask(client)
    saved = db.execute(select(func.count()).select_from(Forecast)).scalar_one()
    past = (now_utc() - dt.timedelta(days=100)).isoformat()
    reply = client.get("/api/v1/predictions/TOY-USD", params={"as_of": past})
    assert reply.status_code == 200, reply.text
    assert reply.json()["price_date"] < past
    assert db.execute(select(func.count()).select_from(Forecast)).scalar_one() == saved


def test_the_record_shows_failures_as_well(client):
    body = client.get("/api/v1/predictions/record").json()
    verdicts = {
        (market, label): (h["range_passed"], h["direction_passed"])
        for market, entry in body["markets"].items()
        for label, h in entry["horizons"].items()
    }
    assert verdicts["volatility", "5d"] == (True, True)
    assert verdicts["crypto", "1d"] == (True, False)
    assert verdicts["stock", "3mo"] == (False, False)


def test_a_due_forecast_is_scored_on_the_bar_that_ends_its_horizon(
    client, db, feed, monkeypatch
):
    """Not on the newest bar, which is days past the horizon by the time it is due."""
    from app.jobs import celery_app as jobs

    cutoff = now_utc() - dt.timedelta(days=40)
    ask(client)
    reply = client.post(
        "/api/v1/forecasts/TOY-USD",
        params={"as_of": cutoff.isoformat()},
        json={"model_key": "master", "horizon": "5d", "store": True, "include_validation": False},
    )
    assert reply.status_code == 200, reply.text
    monkeypatch.setattr("app.db.session.session_scope", lambda: contextlib.nullcontext(db))
    assert jobs.evaluate_due_forecasts()["evaluated"] == 1

    outcome = db.get(Forecast, uuid.UUID(reply.json()["id"])).outcome
    last_seen = dt.datetime.fromisoformat(reply.json()["information_cutoff"]).astimezone(UTC)
    i = (last_seen.date() - feed.origin).days
    assert outcome.realized_value == pytest.approx(
        math.log(feed.path[i + 5] / feed.path[i]), abs=1e-4
    )
