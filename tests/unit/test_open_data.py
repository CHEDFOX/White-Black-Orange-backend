"""The key-free adapters, against canned responses in each source's real shape."""

from __future__ import annotations

import datetime as dt
import io
import json
import zipfile
from decimal import Decimal

import pytest

from app.core.calendars import get_calendar
from app.core.errors import ProviderError, ValidationError
from app.core.timeutil import UTC
from app.forecasting.master.markets import Market
from app.providers import open_data as od
from app.providers.base import ProviderFetchRequest
from app.services.onboarding import candidates, guess_market


class Reply:
    def __init__(self, body: bytes, status: int = 200):
        self.content, self.status_code = body, status

    def json(self):
        return json.loads(self.content)


class Client:
    """Answers by path; records what was asked."""

    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def get(self, path, *, params=None):
        self.asked.append((path, params))
        return self.answer(path, params)

    def close(self):
        pass


def bars(provider, symbol, start, end):
    request = ProviderFetchRequest(
        symbol=symbol,
        start=dt.datetime.combine(start, dt.time(), tzinfo=UTC),
        end=dt.datetime.combine(end, dt.time(23), tzinfo=UTC),
    )
    return provider.fetch_bars(request)


def test_ecb_builds_any_pair_from_two_euro_rates():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(
            "eurofxref-hist.csv",
            "Date,USD,INR,CYP,\n2024-03-05,1.0849,89.9385,N/A,\n2024-03-04,1.0846,89.8800,N/A,\n",
        )
    provider = od.EcbProvider(Client(lambda *_: Reply(buffer.getvalue())))
    batch = bars(provider, "USD/INR", dt.date(2024, 3, 1), dt.date(2024, 3, 6))
    assert [b.close for b in batch.bars] == [Decimal("82.869261"), Decimal("82.900267")]
    assert batch.instrument.currency == "INR"
    # 16:00 in Frankfurt, in winter.
    assert batch.bars[0].bar_close_time == dt.datetime(2024, 3, 4, 15, 0, tzinfo=UTC)
    assert provider.resolve_instrument("EURCYP") is None, "a retired currency has no rate"
    assert provider.resolve_instrument("USDUSD") is None
    assert len(provider._client.asked) == 1, "the file is read once"


def test_binance_pages_and_drops_the_unfinished_day():
    today = dt.datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    first = today - dt.timedelta(days=1200)

    def answer(path, params):
        if params["symbol"] != "BTCUSDT":
            return Reply(b'{"code":-1121}', 400)
        begin = params.get("startTime", int(today.timestamp() * 1000)) // 1000
        rows = []
        for i in range(params["limit"]):
            at = begin + i * 86400
            if at > today.timestamp():
                break
            rows.append([at * 1000, "10", "12", "9", "11", "5", 0, "0", 0, "0", "0", "0"])
        return Reply(json.dumps(rows).encode())

    provider = od.BinanceProvider(Client(answer))
    batch = bars(provider, "BTC-USD", first.date(), today.date())
    assert len(batch.bars) == 1200
    assert batch.bars[-1].event_time == today - dt.timedelta(days=1)
    assert len({b.event_time for b in batch.bars}) == 1200
    assert provider.resolve_instrument("NOPE") is None
    assert provider.resolve_instrument("BTC").symbol == "BTC-USD"


@pytest.mark.parametrize(
    ("symbol", "body"),
    [
        ("VIX", b"DATE,OPEN,HIGH,LOW,CLOSE\n03/04/2024,13.5,13.9,13.1,13.4\n"),
        ("SPX", b"DATE,SPX\n03/04/2024,13.4\n"),
    ],
)
def test_cboe_reads_both_of_its_layouts(symbol, body):
    provider = od.CboeProvider(Client(lambda *_: Reply(body)))
    batch = bars(provider, f"^{symbol}", dt.date(2024, 3, 1), dt.date(2024, 3, 8))
    assert [b.close for b in batch.bars] == [Decimal("13.4")]
    assert batch.bars[0].low <= batch.bars[0].close <= batch.bars[0].high
    assert "dividends are not included" in batch.notes[0]


def test_eia_leaves_out_the_day_oil_went_negative():
    body = b"Date,Price\n2020-04-17,18.31\n2020-04-20,-36.98\n2020-04-21,8.91\n"
    provider = od.EiaProvider(Client(lambda *_: Reply(body)))
    batch = bars(provider, "WTI", dt.date(2020, 4, 1), dt.date(2020, 4, 30))
    assert [str(b.close) for b in batch.bars] == ["18.31", "8.91"]


def test_a_failing_source_says_which_one():
    provider = od.CboeProvider(Client(lambda *_: Reply(b"", 503)))
    with pytest.raises(ProviderError, match="Cboe index history returned status 503"):
        bars(provider, "VIX", dt.date(2024, 3, 1), dt.date(2024, 3, 8))


def test_calendars_follow_the_market():
    saturday, may_day = dt.date(2024, 3, 2), dt.date(2024, 5, 1)
    assert get_calendar("BINANCE").is_trading_day(saturday)
    assert not get_calendar("ECB").is_trading_day(saturday)
    assert not get_calendar("ECB").is_trading_day(may_day)
    assert not get_calendar("ECB").is_trading_day(dt.date(2024, 3, 29)), "Good Friday"
    assert get_calendar("XNYS").is_trading_day(may_day)
    # Indian markets close for Diwali and open on Thanksgiving.
    assert not get_calendar("XNSE").is_trading_day(dt.date(2024, 3, 25)), "Holi"
    assert get_calendar("XNSE").is_trading_day(dt.date(2024, 11, 28))


@pytest.mark.parametrize(
    ("symbol", "market", "name", "first"),
    [
        ("btc", None, "BTC-USD", ("binance", "BTC")),
        ("ETH/USD", None, "ETH-USD", ("binance", "ETH")),
        ("usd/inr", None, "USDINR", ("ecb", "USDINR")),
        ("^VIX", None, "VIX", ("cboe", "VIX")),
        ("oil", Market.COMMODITY, "BRENT", ("eia", "BRENT")),
        ("GOLD", None, "XAUUSD", ("eodhd", "XAUUSD.FOREX")),
        ("AAPL", None, "AAPL", ("eodhd", "AAPL.US")),
        ("BRK.B", None, "BRK-B", ("eodhd", "BRK-B.US")),
        ("RELIANCE.NSE", None, "RELIANCE.NS", ("upstox", "RELIANCE.NS")),
        ("M&M.NSE", None, "M&M.NS", ("upstox", "M&M.NS")),
        ("BTC", Market.STOCK, "BTC", ("eodhd", "BTC.US")),
        ("shib", None, "SHIB-USD", ("binance", "SHIB")),
        # Its own quote currency cannot show that a stablecoin has left a dollar.
        ("USDT", None, "USDT-USD", ("eodhd", "USDT-USD.CC")),
        ("USDC", None, "USDC-USD", ("eodhd", "USDC-USD.CC")),
        ("TON", None, "GRAM-USD", ("binance", "GRAM")),
    ],
)
def test_a_symbol_is_sent_to_the_right_source(symbol, market, name, first):
    stored_as, asks = candidates(symbol, market)
    assert (stored_as, asks[0]) == (name, first)


@pytest.mark.parametrize("bad", ["../etc", "A B", "x?y=1", "", ".", "A/../B", "a%2f"])
def test_text_that_is_not_a_symbol_never_reaches_a_source(bad):
    with pytest.raises(ValidationError):
        candidates(bad)


def test_a_plain_ticker_is_a_stock():
    assert guess_market("TSLA") is Market.STOCK


def day_ms(day):
    return int(dt.datetime.combine(day, dt.time(), tzinfo=UTC).timestamp() * 1000)


TODAY = dt.datetime.now(UTC).date()


@pytest.mark.parametrize(("days_old", "found"), [(0, True), (6, True), (180, False)])
def test_a_pair_no_longer_traded_is_not_offered(days_old, found):
    opened = day_ms(TODAY - dt.timedelta(days=days_old))
    kline = [opened, "1", "1", "1", "1", "5", opened + 1]
    binance = od.BinanceProvider(Client(lambda *_: Reply(json.dumps([kline]).encode())))
    assert (binance.resolve_instrument("TOY") is not None) is found
    candle = [str(opened), "1", "1", "1", "1", "5", "5", "5", "0"]
    okx = od.OkxSpotProvider(
        Client(lambda *_: Reply(json.dumps({"code": "0", "data": [candle]}).encode()))
    )
    assert (okx.resolve_instrument("TOY") is not None) is found


def test_okx_pages_back_and_drops_the_unfinished_day():
    newest = TODAY

    def answer(path, params):
        before = int(params["after"])
        days = [newest - dt.timedelta(days=i) for i in range(150)]
        rows = [
            [str(day_ms(d)), "2", "3", "1", "2.5", "7", "0", "0", "0" if d == newest else "1"]
            for d in days if day_ms(d) < before
        ][:100]
        return Reply(json.dumps({"code": "0", "data": rows}).encode())

    client = Client(answer)
    rows = od.OkxSpotProvider(client)._rows("TOY-USDT", newest - dt.timedelta(days=400), newest)
    assert len(rows) == 149 and len(client.asked) == 2
    assert rows[0].day == newest - dt.timedelta(days=1)
    assert (rows[0].high, rows[0].volume) == (Decimal("3"), Decimal("7"))


def test_okx_tells_an_unknown_coin_from_a_failure():
    unknown = od.OkxSpotProvider(Client(lambda *_: Reply(b'{"code":"51001","data":[]}')))
    assert unknown.resolve_instrument("NOPE") is None
    down = od.OkxSpotProvider(Client(lambda *_: Reply(b"<html>", 502)))
    with pytest.raises(ProviderError):
        down.resolve_instrument("BTC")


def gecko(rows, chart=None):
    def answer(path, params):
        return Reply(json.dumps(chart if path.endswith("market_chart") else rows).encode())

    return od.CoinGeckoProvider(Client(answer))


def test_coingecko_takes_the_largest_coin_and_never_a_namesake():
    rows = [
        {"id": "toy-two", "symbol": "toy", "name": "Toy Two", "market_cap": 5_000_000},
        {"id": "toy-one", "symbol": "toy", "name": "Toy One", "market_cap": 90_000_000},
        {"id": "toy-scam", "symbol": "toy", "name": "Toy Scam", "market_cap": None},
    ]
    found = gecko(rows).resolve_instrument("TOY")
    assert (found.provider_symbol, found.symbol, found.name) == ("toy-one", "TOY-USD", "Toy One")
    # SOL is Solana; another coin with that ticker is not an answer, however large.
    other = [{"id": "sol-x", "symbol": "sol", "name": "Solar Farm", "market_cap": 9e9}]
    assert gecko(other).resolve_instrument("SOL") is None


def test_coingecko_dates_a_midnight_price_as_the_close_of_the_day_before():
    midnight = TODAY - dt.timedelta(days=1)
    chart = {
        "prices": [[day_ms(midnight), 2.0], [day_ms(TODAY), 3.0], [day_ms(TODAY) + 5_000, 4.0]],
        "total_volumes": [[day_ms(midnight), 10.0], [day_ms(TODAY), 9.0]],
    }
    rows = [{"id": "toy", "symbol": "toy", "name": "Toy", "market_cap": 2_000_000}]
    out = gecko(rows, chart)._rows("toy", TODAY - dt.timedelta(days=5), TODAY)
    assert [(r.day, r.close) for r in out] == [
        (TODAY - dt.timedelta(days=2), Decimal("2.0")),
        (TODAY - dt.timedelta(days=1), Decimal("3.0")),
    ], "the price of this moment closes no day"
    assert out[0].volume == Decimal("5.0"), "in coins, not dollars"
