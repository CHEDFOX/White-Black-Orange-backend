"""Shares, indices and futures from any country: found, dated, and in the right unit."""

from __future__ import annotations

import datetime as dt
import gzip
import json
from decimal import Decimal

import pytest

from app.core.calendars import get_calendar
from app.core.errors import ProviderError, ProviderRateLimitError
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import InstrumentType
from app.forecasting.master.markets import Market, market_of
from app.providers.base import ProviderFetchRequest
from app.providers.upstox import UpstoxProvider
from app.providers.yahoo import YahooChartProvider
from app.services.onboarding import candidates, guess_market
from tests.unit.test_open_data import Client, Reply, bars


def stamp(*at: int) -> int:
    return int(dt.datetime(*at, tzinfo=UTC).timestamp())


# --- finding -----------------------------------------------------------------


@pytest.mark.parametrize(("asked", "name", "first"), [
    ("RELIANCE.NSE", "RELIANCE.NS", ("upstox", "RELIANCE.NS")),
    ("nse:reliance", "RELIANCE.NS", ("upstox", "RELIANCE.NS")),
    ("M&M.NS", "M&M.NS", ("upstox", "M&M.NS")),
    ("500325.BO", "500325.BO", ("upstox", "500325.BO")),
    ("7203.T", "7203.T", ("eodhd", "7203.TSE")),
    ("HSBA.L", "HSBA.L", ("eodhd", "HSBA.LSE")),
    ("BRK.B", "BRK-B", ("eodhd", "BRK-B.US")),
    ("INFY.US", "INFY", ("eodhd", "INFY.US")),
    ("GOLD.MCX", "GOLD.MCX", ("upstox", "GOLD.MCX")),
])
def test_a_symbol_names_its_exchange(asked, name, first):
    stored_as, asks = candidates(asked)
    assert (stored_as, asks[0]) == (name, first)


def test_two_companies_with_one_ticker_are_kept_apart():
    assert candidates("SAN.MC")[0] != candidates("SAN.PA")[0]


@pytest.mark.parametrize(("asked", "market", "name", "ask"), [
    ("NIFTY", Market.INDEX, "NSEI", ("upstox", "NSEI")),
    ("^N225", Market.INDEX, "N225", ("yahoo_chart", "^N225")),
    ("SHANGHAI", Market.INDEX, "000001.SS", ("yahoo_chart", "000001.SS")),
    ("^TA125.TA", Market.INDEX, "TA125.TA", ("yahoo_chart", "^TA125.TA")),
    ("COPPER", Market.COMMODITY, "COPPER", ("yahoo_chart", "HG=F")),
    ("GC=F", Market.COMMODITY, "XAUUSD", ("binance", "PAXG")),
    ("USDNGN", Market.FOREX, "USDNGN", ("yahoo_chart", "USDNGN=X")),
    ("USDINR=X", Market.FOREX, "USDINR", ("ecb", "USDINR")),
])
def test_everyday_names_are_understood(asked, market, name, ask):
    assert guess_market(asked) is market
    stored_as, asks = candidates(asked)
    assert stored_as == name
    assert ask in asks


def test_only_a_bare_ticker_is_tried_at_home():
    assert ("upstox", "TCS.NS") in candidates("TCS")[1]
    for named in ("TCS.US", "BRK.B"):
        assert not any(key == "upstox" for key, _ in candidates(named)[1])


def test_a_yield_earns_no_reward_for_owning_companies():
    assert market_of("index", "TNX") is Market.OTHER
    assert market_of("future", "ES=F") is Market.OTHER
    assert market_of("index", "INDIAVIX") is Market.VOLATILITY


# --- calendars ---------------------------------------------------------------


def test_each_exchange_keeps_its_own_week_and_holidays():
    sunday, friday = dt.date(2026, 6, 7), dt.date(2026, 6, 5)
    assert get_calendar("XSAU").is_trading_day(sunday)
    assert not get_calendar("XSAU").is_trading_day(friday)
    assert get_calendar("XKUW").is_trading_day(sunday)
    assert not get_calendar("XTAI").is_trading_day(dt.date(2026, 2, 17)), "lunar new year"
    tokyo = get_calendar("XTKS").session(dt.date(2026, 6, 5))
    assert tokyo is not None and tokyo.open_utc.hour == 0


# --- Yahoo -------------------------------------------------------------------


def chart(meta: dict, stamps=(), closes=(), adjusted=None, events=None) -> dict:
    columns = {k: list(closes) for k in ("open", "high", "low", "close")}
    columns["volume"] = [10] * len(closes)
    indicators = {"quote": [columns], "adjclose": [{"adjclose": list(adjusted or closes)}]}
    return {"chart": {"error": None, "result": [{
        "meta": meta, "timestamp": list(stamps), "indicators": indicators,
        "events": events or {},
    }]}}


def yahoo(body: dict) -> YahooChartProvider:
    return YahooChartProvider(Client(lambda *_: Reply(json.dumps(body).encode())))


LONDON = {
    "symbol": "HSBA.L", "exchangeName": "LSE", "currency": "GBp", "instrumentType": "EQUITY",
    "exchangeTimezoneName": "Europe/London", "priceHint": 2, "longName": "HSBC Holdings plc",
}


def test_pence_become_pounds():
    dividend = {"dividends": {"1": {"amount": 33.3, "date": stamp(2024, 3, 6)}}}
    source = yahoo(chart(LONDON, [stamp(2024, 3, 5, 8)], [1230.6], events=dividend))
    batch = bars(source, "HSBA.L", dt.date(2024, 3, 1), dt.date(2024, 3, 8))
    assert (batch.bars[0].close, batch.bars[0].currency) == (Decimal("12.306"), "GBP")
    assert batch.instrument.exchange_code == "XLON"
    paid = source.fetch_corporate_actions("HSBA.L", dt.date(2024, 3, 1), dt.date(2024, 3, 8))
    assert (paid[0].cash_amount, paid[0].currency) == (Decimal("0.333"), "GBP")


def test_a_day_has_one_stamp_however_yahoo_writes_it():
    gold = {
        "symbol": "GC=F", "exchangeName": "CMX", "currency": "USD", "instrumentType": "FUTURE",
        "exchangeTimezoneName": "America/New_York", "priceHint": 2, "shortName": "Gold Feb 27",
    }
    # Midnight in New York, and the time of the last trade on a short day.
    days = [stamp(2024, 3, 4, 5), stamp(2024, 3, 5, 14, 30), stamp(2024, 3, 5, 18)]
    batch = bars(yahoo(chart(gold, days, [2100, 2110, 2120])), "GC=F",
                 dt.date(2024, 3, 1), dt.date(2024, 3, 8))
    assert [b.event_time.date() for b in batch.bars] == [dt.date(2024, 3, 4), dt.date(2024, 3, 5)]
    assert {b.event_time.hour for b in batch.bars} == {6}
    assert batch.bars[-1].close == 2120, "the later of two bars for one day is the final one"
    assert batch.instrument.name.startswith("Gold, COMEX futures"), "not one contract's name"


def test_the_day_in_progress_is_a_quote_and_not_a_bar():
    now = now_utc()
    meta = {
        **LONDON, "symbol": "TOY", "exchangeName": "CCY", "currency": "USD", "priceHint": 4,
        "regularMarketPrice": 1.25, "regularMarketTime": int(now.timestamp()),
        "regularMarketDayHigh": 1.3, "regularMarketDayLow": 1.1, "previousClose": 1.0,
        "currentTradingPeriod": {"regular": {
            "start": int(now.timestamp()) - 60, "end": int(now.timestamp()) + 60}},
    }
    source = yahoo(chart(meta, [int(now.timestamp())], [1.2]))
    today = now.date()
    assert bars(source, "TOY", today - dt.timedelta(days=3), today).bars == ()
    quote = source.fetch_quote("TOY")
    assert (quote.last, quote.previous_close, quote.market_open) == (
        Decimal("1.2500"), Decimal("1.0000"), True
    )
    assert (quote.day.open, quote.day.high, quote.day.low, quote.day.close) == (
        Decimal("1.2000"), Decimal("1.3000"), Decimal("1.1000"), Decimal("1.2500")
    )
    assert quote.day.is_partial and quote.is_delayed is False


def test_an_unknown_exchange_is_not_called_real_time():
    meta = {**LONDON, "exchangeName": "NEW", "regularMarketPrice": 5, "regularMarketTime": 1}
    quote = yahoo(chart(meta)).fetch_quote("X")
    assert quote.is_delayed and quote.delay_minutes is None


def test_unknown_and_busy_are_different_answers():
    missing = YahooChartProvider(Client(lambda *_: Reply(b"{}", 404)))
    assert missing.resolve_instrument("NOPE") is None
    broken = YahooChartProvider(Client(lambda *_: Reply(b"{}", 500)))
    with pytest.raises(ProviderError):
        broken.resolve_instrument("AAPL")


def test_yahoo_is_left_alone_after_it_refuses():
    asked = []

    def refuse(path, _params):
        asked.append(path)
        raise ProviderRateLimitError("429")

    source = YahooChartProvider(Client(refuse))
    for _ in range(3):
        with pytest.raises(ProviderRateLimitError):
            source.resolve_instrument("AAPL")
    assert len(asked) == 1


# --- Upstox ------------------------------------------------------------------


def expiry(days: int) -> int:
    return int((now_utc() + dt.timedelta(days=days)).timestamp() * 1000)


def future(days: int, key: str) -> dict:
    return {
        "segment": "MCX_FO", "instrument_type": "FUT", "exchange": "MCX", "expiry": expiry(days),
        "underlying_symbol": "GOLD", "trading_symbol": f"GOLD FUT {key}",
        "instrument_key": f"MCX_FO|{key}", "name": "GOLD",
    }


def share(exchange: str, ticker: str, kind: str, isin: str, token: str = "1") -> dict:
    return {
        "segment": f"{exchange}_EQ", "instrument_type": kind, "exchange": exchange,
        "trading_symbol": ticker, "name": f"{ticker} LTD", "isin": isin,
        "instrument_key": f"{exchange}_EQ|{isin}", "exchange_token": token,
    }


LISTS = {
    "NSE": [
        share("NSE", "RELIANCE", "EQ", "INE002A01018"),
        share("NSE", "GOLDBEES", "EQ", "INF204KB17I5"),
        share("NSE", "BOND", "SG", "IN0020200054"),
        {"segment": "NSE_INDEX", "instrument_type": "INDEX", "exchange": "NSE",
         "name": "Nifty 50", "trading_symbol": "NIFTY", "instrument_key": "NSE_INDEX|Nifty 50"},
    ],
    "BSE": [share("BSE", "RELIANCE", "A", "INE002A01018", token="500325")],
    "MCX": [future(40, "2"), future(2, "1"), future(100, "3")],
}


def upstox(candles=None) -> UpstoxProvider:
    def answer(path, _params):
        if path.endswith(".json.gz"):
            exchange = path.rsplit("/", 1)[1].removesuffix(".json.gz")
            return Reply(gzip.compress(json.dumps(LISTS[exchange]).encode()))
        found = candles(path) if candles else []
        return Reply(json.dumps({"status": "success", "data": {"candles": found}}).encode())

    client = Client(answer)
    source = UpstoxProvider(client, client)
    source.asked = client.asked
    return source


def test_upstox_finds_shares_funds_indices_and_bse_numbers():
    source = upstox()
    reliance = source.resolve_instrument("RELIANCE.NS")
    assert (reliance.provider_symbol, reliance.currency) == ("NSE_EQ|INE002A01018", "INR")
    assert source.resolve_instrument("500325.BO").symbol == "RELIANCE.BO"
    assert source.resolve_instrument("GOLDBEES.NS").instrument_type == InstrumentType.ETF
    assert source.resolve_instrument("NSEI").name == "Nifty 50"
    assert source.resolve_instrument(reliance.provider_symbol) is reliance
    for unknown in ("BOND.NS", "NOPE.NS", "AAPL", "7203.T"):
        assert source.resolve_instrument(unknown) is None
    assert len(source.asked) == 2, "each list is read once"
    assert source.lists_all("NOPE.NS")
    assert not source.lists_all("N225"), "it has only a few of the indices"


def test_mcx_means_the_contract_people_are_trading():
    found = upstox().resolve_instrument("GOLD.MCX")
    assert found.provider_symbol == "MCX_FO|2", "the nearest expires in two days"
    month = f"{now_utc() + dt.timedelta(days=40):%b%y}".upper()
    assert found.symbol == f"GOLD-{month}.MCX"
    assert market_of(found.instrument_type, found.symbol) is Market.COMMODITY


def test_ten_years_is_asked_for_in_spans_upstox_answers():
    def candles(path):
        assert "NSE_EQ%7CINE002A01018" in path
        return [["2024-03-05T00:00:00+05:30", 100, 104, 99, 103, 5000, 0]]

    source = upstox(candles)
    request = ProviderFetchRequest(
        symbol="RELIANCE.NS", start=dt.datetime(2010, 1, 1, tzinfo=UTC),
        end=dt.datetime(2024, 3, 8, tzinfo=UTC),
    )
    batch = source.fetch_bars(request)
    assert batch.bars[0].close == 103
    assert batch.bars[0].event_time == dt.datetime(2024, 3, 5, 3, 45, tzinfo=UTC)
    assert sum("/days/1/" in path for path, _ in source.asked) == 2


def test_upstox_live_price_is_the_newest_minute():
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    today = now_utc().astimezone(ist).date()

    def candles(path):
        if "intraday" in path:
            return [
                [f"{today}T09:16:00+05:30", 101, 107, 100, 106, 20, 0],
                [f"{today}T09:15:00+05:30", 100, 102, 98, 101, 10, 0],
            ]
        return [[f"{today}T00:00:00+05:30", 1, 1, 1, 1, 1, 0],
                [f"{today - dt.timedelta(days=1)}T00:00:00+05:30", 90, 99, 90, 95, 1, 0]]

    quote = upstox(candles).fetch_quote("RELIANCE.NS")
    assert (quote.last, quote.previous_close, quote.day.volume) == (106, 95, 30)
    assert (quote.day.open, quote.day.high, quote.day.low) == (100, 107, 98)


def test_upstox_after_hours_gives_the_last_day_and_says_when():
    def candles(path):
        return [] if "intraday" in path else [
            ["2024-03-05T00:00:00+05:30", 100, 104, 99, 103, 5000, 0],
            ["2024-03-04T00:00:00+05:30", 100, 104, 99, 100, 5000, 0],
        ]

    quote = upstox(candles).fetch_quote("RELIANCE.NS")
    assert (quote.last, quote.previous_close, quote.market_open) == (103, 100, False)
    assert quote.event_time == dt.datetime(2024, 3, 5, 10, 0, tzinfo=UTC)
