"""A live price and a chart for any symbol, and what happens when a source is down."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_db
from app.core.errors import ProviderRateLimitError
from app.core.timeutil import now_utc
from app.main import app
from app.providers.base import ProviderInstrument, ProviderQuote
from app.providers.open_data import _coin_quote, _milliseconds
from app.services import live, onboarding
from tests.integration.test_predictions import FakeBinance

pytestmark = pytest.mark.database


class Market(FakeBinance):
    """A source with ``listed`` symbols, ``days`` of history and a live price."""

    def __init__(self, *listed, days=700, kind="equity", renamed=None, refuses=False):
        super().__init__()
        self.listed, self.kind, self.renamed = listed, kind, renamed or {}
        self.path = self.path[-days:]
        self.origin = self.until - dt.timedelta(days=days - 1)
        self.refuses, self.quotes = refuses, 0

    def resolve_instrument(self, symbol, *, exchange_hint=None):
        if self.refuses:
            raise ProviderRateLimitError("busy")
        if symbol not in self.listed and symbol not in self.renamed.values():
            return None
        name = self.renamed.get(symbol, symbol)
        return ProviderInstrument(
            provider_symbol=name, symbol=name, name=name, exchange_code="BINANCE",
            currency="INR", instrument_type=self.kind, timezone="UTC",
        )

    def fetch_quote(self, symbol):
        self.quotes += 1
        if self.down:
            raise ProviderRateLimitError("busy")
        today = _milliseconds(now_utc().date())
        yesterday = [today - 86_400_000, "90", "99", "80", "100", "1"]
        return _coin_quote([yesterday, [today, "100", "110", "95", "105", "7"]])


@pytest.fixture
def client(db):
    app.dependency_overrides[get_db] = lambda: db
    live._held.clear()
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def sources(monkeypatch):
    def use(**providers):
        for module in (onboarding, live):
            monkeypatch.setattr(module, "active_provider_keys", lambda: list(providers))
            monkeypatch.setattr(module, "get_provider", providers.__getitem__)
        return providers

    return use


def get(client, path, **params):
    return client.get(f"/api/v1/market-data/{path}", params=params)


def test_a_symbol_nobody_asked_for_before_has_a_live_price_and_a_chart(client, sources):
    used = sources(upstox=Market("TCS.NS"))
    reply = get(client, "TCS.NS/live").json()
    assert (reply["price"], reply["change"], reply["change_percent"]) == ("105", "5", 5.0)
    assert reply["market_open"] is True
    assert reply["may_be_shown_to_others"] is False
    today = reply["today"]
    assert (today["o"], today["h"], today["l"], today["c"]) == ("100", "110", "95", "105")

    chart = get(client, "TCS.NS/candles").json()
    assert chart["count"] == 700
    # The live candle goes straight after the last finished one.
    last, live_day = (dt.datetime.fromisoformat(t) for t in (chart["last"], today["t"]))
    assert live_day - last == dt.timedelta(days=1)
    get(client, "TCS.NS/live")
    assert used["upstox"].quotes == 1, "one call serves everyone watching for a few seconds"


def test_a_chart_of_the_past_never_loads_anything_new(client, sources):
    sources(upstox=Market("TCS.NS"))
    assert get(client, "TCS.NS/candles", as_of="2024-06-01T00:00:00Z").status_code == 404


def test_without_a_live_source_the_last_close_is_given_and_called_that(client, sources):
    used = sources(upstox=Market("TCS.NS"))
    chart = get(client, "TCS.NS/candles").json()
    used["upstox"].down = True
    reply = get(client, "TCS.NS/live").json()
    assert Decimal(reply["price"]) == Decimal(chart["candles"][-1]["c"])
    assert reply["today"] is None and reply["is_delayed"] is True
    assert "last daily price" in reply["notes"][-1]


def test_a_daily_source_takes_todays_price_from_one_that_is_live(client, sources):
    ecb, yahoo = Market("USDINR", kind="currency"), Market()
    ecb.fetch_quote = lambda symbol: None
    asked = []

    def quote(symbol):
        asked.append(symbol)
        return ProviderQuote(event_time=now_utc(), currency="INR", last=Decimal("93.5"))

    yahoo.fetch_quote = quote
    sources(ecb=ecb, yahoo_chart=yahoo)
    assert get(client, "USDINR/live").json()["price"] == "93.5"
    assert asked == ["USDINR=X"]


def test_a_bare_ticker_the_us_does_not_have_is_read_as_indian(db, sources):
    used = sources(yahoo_chart=Market("AAPL"), upstox=Market("TCS.NS"))
    found = onboarding.ensure_instrument(db, "TCS")
    assert found.instrument.symbol == "TCS.NS"
    assert "no US share has that ticker" in found.notes[0]
    # Known by the short name from now on, and still says which share it is.
    used["yahoo_chart"].refuses = used["upstox"].refuses = True
    again = onboarding.ensure_instrument(db, "TCS")
    assert (again.instrument.id, again.notes[:1]) == (found.instrument.id, found.notes[:1])


def test_a_silent_us_source_is_mentioned_and_not_remembered(db, sources):
    used = sources(yahoo_chart=Market("TCS", refuses=True), upstox=Market("TCS.NS"))
    found = onboarding.ensure_instrument(db, "TCS")
    assert found.instrument.symbol == "TCS.NS"
    assert "write TCS.US" in found.notes[0]
    used["yahoo_chart"].refuses = False
    assert onboarding.ensure_instrument(db, "TCS").instrument.symbol == "TCS"


def test_a_share_that_stopped_trading_is_refused_with_the_date(db, sources):
    source = Market("OLD.L")
    known = source.resolve_instrument("OLD.L")
    gone = replace(known, last_traded=dt.datetime(2022, 7, 22, tzinfo=dt.UTC))
    source.resolve_instrument = lambda *_a, **_k: gone
    sources(yahoo_chart=source)
    with pytest.raises(onboarding.NotFoundError, match="last traded on 22 July 2022"):
        onboarding.ensure_instrument(db, "OLD.L")


def test_a_young_mcx_contract_is_charted_itself_and_forecast_from_the_world_price(
    client, db, sources
):
    contract = Market("GOLD.MCX", days=120, kind="future", renamed={"GOLD.MCX": "GOLD-FEB27.MCX"})
    sources(upstox=contract, binance=Market("PAXG", kind="commodity"))
    chart = get(client, "GOLD.MCX/candles").json()
    assert (chart["symbol"], chart["count"]) == ("GOLD-FEB27.MCX", 120)
    found = onboarding.ensure_instrument(db, "GOLD.MCX")
    assert found.instrument.symbol == "PAXG"
    assert "world price in US dollars" in found.notes[-1]


def test_an_mcx_contract_with_enough_history_speaks_for_itself(db, sources):
    contract = Market("ZINC.MCX", days=400, kind="future", renamed={"ZINC.MCX": "ZINC-MAR27.MCX"})
    sources(upstox=contract)
    assert onboarding.ensure_instrument(db, "ZINC.MCX").instrument.symbol == "ZINC-MAR27.MCX"


def test_a_short_mcx_contract_with_no_world_price_is_returned_as_it_is(db, sources):
    contract = Market("ZINC.MCX", days=60, kind="future", renamed={"ZINC.MCX": "ZINC-JAN27.MCX"})
    sources(upstox=contract)
    assert onboarding.ensure_instrument(db, "ZINC.MCX").instrument.symbol == "ZINC-JAN27.MCX"
