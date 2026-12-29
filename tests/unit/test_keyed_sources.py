"""Alpaca and Twelve Data, against replies in the shape their own pages show."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from app.core.errors import ProviderError, ProviderRateLimitError, UnsupportedError
from app.core.timeutil import UTC
from app.db.models.enums import AdjustmentBasis, InstrumentType
from app.providers import alpaca, registry, twelvedata
from app.providers.alpaca import AlpacaProvider
from app.providers.http import RateLimiter
from app.providers.twelvedata import TwelveDataProvider
from tests.unit.test_open_data import Client, Reply, bars


def at(*when: int) -> dt.datetime:
    return dt.datetime(*when, tzinfo=UTC)


def reply(body: dict, status: int = 200) -> Reply:
    return Reply(json.dumps(body).encode(), status)


@pytest.fixture
def clock(monkeypatch):
    def stop(moment: dt.datetime) -> None:
        for module in (alpaca, twelvedata):
            monkeypatch.setattr(module, "now_utc", lambda: moment)

    return stop


# --- Alpaca ------------------------------------------------------------------

ASSET = {
    "id": "b0b6dd9d-8b9b-48a9-ba46-b9d54906e415", "class": "us_equity", "exchange": "NASDAQ",
    "symbol": "AAPL", "name": "Apple Inc. Common Stock", "status": "active", "tradable": True,
}
SNAPSHOT = {
    "symbol": "AAPL",
    "latestTrade": {"p": 172.55, "s": 229, "t": "2022-08-17T14:19:30.735811394Z", "x": "V"},
    "dailyBar": {"o": 172.62, "h": 173.71, "l": 171.6618, "c": 173.03, "v": 56457,
                 "t": "2022-08-17T04:00:00Z"},
    "prevDailyBar": {"o": 171.5, "h": 173.39, "l": 171.345, "c": 173.19, "v": 54091,
                     "t": "2022-08-16T04:00:00Z"},
}


def bar(day: str, close: float) -> dict:
    return {"o": close, "h": close + 1, "l": close - 1, "c": close, "v": 100, "n": 5, "vw": close,
            "t": f"{day}T04:00:00Z"}


def market(asset=None, snapshot=None, pages=()) -> AlpacaProvider:
    left = list(pages)

    def answer(path, _params):
        if "/assets/" in path:
            return reply(asset) if asset else reply({"message": "asset not found"}, 404)
        return reply(snapshot if path.endswith("/snapshot") else left.pop(0))

    client = Client(answer)
    source = AlpacaProvider(client)
    source.asked = client.asked
    return source


def test_alpaca_reads_every_page_of_history_on_the_basis_asked_for():
    source = market(ASSET, pages=[
        {"symbol": "AAPL", "bars": [bar("2024-06-06", 194.5)], "next_page_token": "QUFQ"},
        {"symbol": "AAPL", "bars": [bar("2024-06-07", 196.9)], "next_page_token": None},
    ])
    batch = bars(source, "AAPL", dt.date(2024, 6, 1), dt.date(2024, 6, 9))
    # Stamped at midnight in New York, stored at that day's opening bell.
    assert [b.event_time for b in batch.bars] == [at(2024, 6, 6, 13, 30), at(2024, 6, 7, 13, 30)]
    assert batch.bars[-1].close == Decimal("196.9")
    first, second = (params for path, params in source.asked if path.endswith("/bars"))
    assert (first["adjustment"], first["feed"], "page_token" in first) == ("raw", "sip", False)
    assert second["page_token"] == "QUFQ"
    source = market(ASSET, pages=[{"bars": None, "next_page_token": None}])
    source._rows_on(AdjustmentBasis.TOTAL_RETURN, "AAPL", dt.date(2024, 6, 1), dt.date(2024, 6, 9))
    assert source.asked[-1][1]["adjustment"] == "all"


def test_alpaca_is_not_asked_for_the_minutes_the_free_plan_leaves_out(clock):
    clock(at(2024, 6, 7, 20, 5))
    source = market(ASSET, pages=[{"bars": [], "next_page_token": None}])
    source._rows("AAPL", dt.date(2024, 6, 1), dt.date(2024, 6, 7))
    assert source.asked[-1][1]["end"] == "2024-06-07T19:49:00Z"


def test_alpaca_live_price_with_the_day_so_far(clock):
    clock(at(2022, 8, 17, 14, 20))
    source = market(ASSET, SNAPSHOT)
    quote = source.fetch_quote("AAPL")
    assert source.asked[-1][1] == {"feed": "iex"}, "the only live feed without a subscription"
    assert (quote.last, quote.previous_close) == (Decimal("172.55"), Decimal("173.19"))
    assert quote.event_time == at(2022, 8, 17, 14, 19, 30).replace(microsecond=735811)
    assert quote.market_open is True
    assert quote.is_delayed is False
    assert (quote.day.event_time, quote.day.close) == (at(2022, 8, 17, 13, 30), Decimal("172.55"))
    assert quote.day.volume is None, "one exchange's volume would look like a quiet day"


def test_alpaca_before_the_days_first_bar(clock):
    clock(at(2022, 8, 18, 12, 0))
    early = {**SNAPSHOT, "latestTrade": {"p": 174, "s": 1, "t": "2022-08-18T11:59:00Z"}}
    quote = market(ASSET, early).fetch_quote("AAPL")
    assert (quote.last, quote.previous_close) == (174, Decimal("173.03"))
    assert (quote.day, quote.market_open) == (None, False)


def test_alpaca_names_share_classes_with_a_dot():
    source = market({**ASSET, "symbol": "BRK.B", "exchange": "NYSE", "name": "Berkshire B"})
    found = source.resolve_instrument("BRK-B")
    assert source.asked[0][0] == "/v2/assets/BRK.B"
    assert (found.provider_symbol, found.symbol, found.mic) == ("BRK.B", "BRK-B", "XNYS")
    source.resolve_instrument("BRK-B")
    assert len(source.asked) == 1


def test_alpaca_what_it_does_not_have():
    assert market().resolve_instrument("TCS") is None
    assert market({**ASSET, "status": "inactive"}).resolve_instrument("AAPL") is None
    fund = market({**ASSET, "name": "Vanguard Total Stock Market ETF", "exchange": "ARCA"})
    assert fund.resolve_instrument("VTI").instrument_type == InstrumentType.ETF
    # Not the same as unknown: it is a US share, only not one the free plan prices.
    with pytest.raises(UnsupportedError, match="OTC"):
        market({**ASSET, "exchange": "OTC"}).resolve_instrument("TCEHY")


def test_a_refused_key_is_named_without_showing_it():
    source = AlpacaProvider(Client(lambda *_: Reply(b"<html>401</html>", 401)))
    with pytest.raises(ProviderError, match="did not accept the key"):
        source.resolve_instrument("AAPL")


# --- Twelve Data -------------------------------------------------------------

PAIRS = {"status": "ok", "data": [
    {"symbol": "USD/INR", "currency_base": "US Dollar", "currency_quote": "Indian Rupee"},
]}
RUPEE = {
    "symbol": "USD/INR", "name": "US Dollar / Indian Rupee", "exchange": "Forex",
    "datetime": "2026-12-29", "timestamp": 1798488000, "last_quote_at": 1798573140,
    "open": "93.4", "high": "93.6", "low": "93.3", "close": "93.5", "previous_close": "93.45",
    "is_market_open": True,
}
SPY = {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "currency": "USD", "exchange": "NYSE",
       "mic_code": "ARCX", "country": "United States"}


def data(**answers) -> TwelveDataProvider:
    client = Client(lambda path, _params: reply(
        answers.get(path.strip("/"), {"status": "ok", "data": []})
    ))
    source = TwelveDataProvider(client)
    source.asked = client.asked
    return source


def test_twelve_data_live_currency(clock):
    clock(at(2026, 12, 29, 19, 40))
    source = data(forex_pairs=PAIRS, quote=RUPEE)
    quote = source.fetch_quote("USD/INR")
    assert (quote.last, quote.currency, quote.previous_close) == (
        Decimal("93.5"), "INR", Decimal("93.45")
    )
    assert quote.event_time == at(2026, 12, 29, 19, 39)
    assert quote.market_open is True
    assert (quote.day.event_time, quote.day.high) == (at(2026, 12, 29), Decimal("93.6"))
    source.fetch_quote("USD/INR")
    assert [path for path, _ in source.asked].count("/forex_pairs") == 1


def test_a_currency_day_that_has_only_begun_in_asia_is_not_drawn_yet(clock):
    clock(at(2026, 12, 29, 22, 30))
    source = data(forex_pairs=PAIRS, quote={**RUPEE, "datetime": "2026-12-30"})
    quote = source.fetch_quote("USD/INR")
    assert (quote.last, quote.day) == (Decimal("93.5"), None)


def test_twelve_data_history_leaves_out_the_weekend():
    def row(day, close):
        return {"datetime": day, "open": close, "high": close, "low": close, "close": close}

    source = data(forex_pairs=PAIRS, time_series={"status": "ok", "values": [
        row("2026-12-28", "93.4"), row("2026-12-27", "93.1"), row("2026-12-24", "93.2"),
    ]})
    batch = bars(source, "USD/INR", dt.date(2026, 12, 21), dt.date(2026, 12, 28))
    assert [b.close for b in batch.bars] == [Decimal("93.2"), Decimal("93.4")]
    asked = source.asked[-1][1]
    assert asked["end_date"] == "2026-12-29", "it leaves out the end date itself"
    assert "adjust" not in asked


def test_twelve_data_us_funds_and_unknown_names():
    found = data(etf={"status": "ok", "data": [SPY]}).resolve_instrument("SPY")
    assert (found.instrument_type, found.exchange_code) == (InstrumentType.ETF, "ARCX")
    assert data().resolve_instrument("NOPE") is None
    assert data(forex_pairs=PAIRS).resolve_instrument("USD/ZZZ") is None


def test_twelve_data_is_left_alone_when_the_allowance_is_used_up():
    source = data(forex_pairs={"code": 429, "message": "out of credits", "status": "error"})
    for _ in range(3):
        with pytest.raises(ProviderRateLimitError):
            source.resolve_instrument("USD/INR")
    assert len(source.asked) == 1


@pytest.mark.parametrize(("code", "error", "says"), [
    (401, ProviderError, "did not accept the key"),
    (403, UnsupportedError, "free plan does not include"),
    (500, ProviderError, "status 500"),
])
def test_twelve_data_errors_hidden_in_a_good_status(code, error, says):
    source = data(stocks={"code": code, "message": "the key abc123", "status": "error"})
    with pytest.raises(error, match=says) as caught:
        source.resolve_instrument("AAPL")
    assert "abc123" not in caught.value.message


# --- both --------------------------------------------------------------------


def test_neither_is_used_without_its_key(monkeypatch):
    for name in ("alpaca_api_key_id", "alpaca_api_secret_key", "twelvedata_api_key"):
        monkeypatch.setattr(registry.settings, name, None)
    assert not {"alpaca", "twelvedata"} & set(registry.active_provider_keys())
    assert "ALPACA_API_KEY_ID" in registry.unavailable_reason("alpaca")
    monkeypatch.setattr(registry.settings, "twelvedata_api_key", "x")
    monkeypatch.setattr(registry.settings, "alpaca_api_key_id", "x")
    assert "twelvedata" in registry.active_provider_keys()
    assert "alpaca" not in registry.active_provider_keys(), "half a key is no key"


def test_nobody_is_kept_waiting_for_a_small_allowance():
    limiter = RateLimiter(2, 60.0, max_wait=1.0)
    limiter.acquire()
    limiter.acquire()
    with pytest.raises(ProviderRateLimitError, match="used up"):
        limiter.acquire()
