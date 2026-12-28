"""Daily prices for the markets EODHD's demo key does not cover, without a key.

Four small adapters over public files and endpoints:

=========  ==============================  =====================================
key        serves                          from
=========  ==============================  =====================================
binance    crypto, in USDT                 Binance's market-data-only endpoint
ecb        currency pairs                  ECB euro reference rates
cboe       volatility and US indices       Cboe's daily index files
eia        Brent, WTI, Henry Hub gas       US EIA spot prices, GitHub mirror
=========  ==============================  =====================================

They share one shape -- fetch rows, stamp them from the venue's calendar -- so
each adapter only says where its rows come from. None of these series has
dividends or splits, so the raw and total-return bases hold the same numbers;
for the price indices that means dividends are *not* included, and the batch
says so.
"""

from __future__ import annotations

import abc
import csv
import datetime as dt
import decimal
import io
import time
import zipfile
from typing import NamedTuple

from app.core.calendars import get_calendar
from app.core.errors import ProviderError, UnsupportedError
from app.core.timeutil import UTC, ensure_utc, now_utc
from app.db.models.enums import AdjustmentBasis, InstrumentType
from app.providers.base import (
    BarBatch,
    HealthStatus,
    MarketDataProvider,
    ProviderBar,
    ProviderCapabilities,
    ProviderFetchRequest,
    ProviderInstrument,
)
from app.providers.http import ProviderHttpClient

# Whole-history files are re-read for each basis and refresh; keep them briefly.
_CACHE_SECONDS = 600


class Row(NamedTuple):
    day: dt.date
    open: decimal.Decimal
    high: decimal.Decimal
    low: decimal.Decimal
    close: decimal.Decimal
    volume: decimal.Decimal | None = None


def _number(text: str | None) -> decimal.Decimal | None:
    try:
        value = decimal.Decimal((text or "").strip())
    except decimal.InvalidOperation:
        return None
    return value if value.is_finite() and value > 0 else None


def _capabilities(
    key: str, name: str, types: set[str], *, licence: str, attribution: str,
    caveats: tuple[str, ...], redistribution: bool = False, official: bool = True,
) -> ProviderCapabilities:
    return ProviderCapabilities(
        provider_key=key,
        display_name=name,
        kinds=frozenset({"prices"}),
        resolutions=frozenset({"1d"}),
        adjustment_bases=frozenset({AdjustmentBasis.RAW, AdjustmentBasis.TOTAL_RETURN}),
        instrument_types=frozenset(types),
        exchanges=None,
        max_history=None,
        official_api=official,
        redistribution_allowed=redistribution,
        attribution_text=attribution,
        licence_summary=licence,
        caveats=caveats,
    )


BINANCE = _capabilities(
    "binance", "Binance market data", {InstrumentType.CRYPTO, InstrumentType.COMMODITY},
    licence="Public market-data endpoint, subject to Binance's terms of use.",
    attribution="Crypto prices from Binance.",
    caveats=(
        "Quoted in USDT, a token meant to track the dollar, and stored as USD.",
        "One venue's price, not a market-wide average.",
    ),
)
ECB = _capabilities(
    "ecb", "ECB euro reference rates", {InstrumentType.CURRENCY},
    licence="Free to reuse when the ECB is named as the source.",
    attribution="Source: European Central Bank.",
    caveats=(
        "One rate a day, set around 14:15 Frankfurt time: no intraday range.",
        "Pairs without the euro are computed from two euro rates.",
        "For information only; the ECB says not to use it for transactions.",
    ),
    redistribution=True,
)
CBOE = _capabilities(
    "cboe", "Cboe index history", {InstrumentType.INDEX},
    licence="Published for personal use; showing Cboe data to others needs a licence.",
    attribution="Index values from Cboe Global Markets.",
    caveats=("Price indices: dividends are not included in the level.",),
)
EIA = _capabilities(
    "eia", "US EIA spot energy prices", {InstrumentType.COMMODITY},
    licence="US government data in the public domain, read from a GitHub mirror.",
    attribution="Source: US Energy Information Administration.",
    caveats=(
        "Published several days late.",
        "Read from the community-run datasets/oil-prices and datasets/natural-gas "
        "repositories, not from the EIA itself.",
    ),
    redistribution=True,
    official=False,
)


class _DailyProvider(MarketDataProvider):
    base_url: str
    # Close of the bar to the moment the source publishes it.
    lag: dt.timedelta
    probe: str
    batch_note: str | None = None

    def __init__(self, client: ProviderHttpClient | None = None) -> None:
        self._client = client or ProviderHttpClient(
            base_url=self.base_url,
            provider_key=self.key,
            headers={"User-Agent": "StockIntelligencePlatform/0.1"},
            rate_limit_per_minute=60,
        )
        self._cache: dict[str, tuple[float, bytes]] = {}

    @abc.abstractmethod
    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        """Rows for ``symbol`` in the window, any order."""

    def _download(self, path: str) -> bytes:
        held = self._cache.get(path)
        if held and time.monotonic() - held[0] < _CACHE_SECONDS:
            return held[1]
        response = self._client.get(path)
        if response.status_code != 200:
            raise ProviderError(
                f"{self.capabilities.display_name} returned status "
                f"{response.status_code} for {path}",
                details={"provider": self.key, "path": path, "status": response.status_code},
            )
        self._cache[path] = (time.monotonic(), response.content)
        return response.content

    def fetch_bars(self, request: ProviderFetchRequest) -> BarBatch:
        if request.resolution != "1d":
            raise UnsupportedError(f"{self.key} serves daily bars only")
        instrument = self.resolve_instrument(request.symbol)
        if instrument is None:
            raise ProviderError(
                f"{self.capabilities.display_name} has no series {request.symbol!r}",
                details={"provider": self.key, "symbol": request.symbol},
            )
        start = ensure_utc(request.start, field="start")
        end = ensure_utc(request.end, field="end")
        calendar = get_calendar(instrument.exchange_code)
        now = now_utc()
        bars: list[ProviderBar] = []
        for row in self._rows(instrument.provider_symbol, start.date(), end.date()):
            if not start.date() <= row.day <= end.date():
                continue
            close_local = calendar.early_closes.get(row.day, calendar.close_time)
            opened, closed = (
                dt.datetime.combine(row.day, at, tzinfo=calendar.tz).astimezone(UTC)
                for at in (calendar.open_time, close_local)
            )
            # Today's bar is still moving until the day is over.
            if closed > now:
                continue
            bars.append(
                ProviderBar(
                    event_time=opened,
                    bar_close_time=closed,
                    open=row.open,
                    high=row.high,
                    low=row.low,
                    close=row.close,
                    volume=row.volume,
                    currency=instrument.currency,
                    resolution="1d",
                    adjustment_basis=request.adjustment_basis,
                )
            )
        bars.sort(key=lambda b: b.event_time)
        return BarBatch(
            instrument=instrument,
            resolution="1d",
            adjustment_basis=request.adjustment_basis,
            bars=tuple(bars),
            availability_lag=self.lag,
            requested_start=start,
            requested_end=end,
            notes=(self.batch_note,) if self.batch_note else (),
        )

    def health_check(self) -> HealthStatus:
        started = time.perf_counter()
        try:
            found = self.resolve_instrument(self.probe) is not None
            detail = "" if found else f"{self.probe} is no longer served"
        except Exception as exc:
            found, detail = False, f"{type(exc).__name__}: {exc}"
        return HealthStatus(
            provider_key=self.key,
            healthy=found,
            checked_at=now_utc(),
            latency_ms=(time.perf_counter() - started) * 1000,
            detail=detail,
        )

    def close(self) -> None:
        self._client.close()


class BinanceProvider(_DailyProvider):
    capabilities = BINANCE
    base_url = "https://data-api.binance.vision"
    lag = dt.timedelta(minutes=5)
    probe = "BTC"
    _KLINES = "/api/v3/klines"
    # Tokens that stand for an ounce of gold: they move with gold, not crypto.
    _GOLD = frozenset({"PAXG", "XAUT"})

    @staticmethod
    def coin(symbol: str) -> str:
        text = symbol.upper().replace("/", "").replace("-", "").replace("_", "")
        for tail in ("USDT", "USD"):
            if text.endswith(tail) and len(text) > len(tail):
                return text[: -len(tail)]
        return text

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        coin = self.coin(symbol)
        if not coin.isascii() or not coin.isalnum() or len(coin) > 15:
            return None
        response = self._client.get(
            self._KLINES, params={"symbol": f"{coin}USDT", "interval": "1d", "limit": 1}
        )
        if response.status_code == 400:
            return None
        self._check(response)
        gold = coin in self._GOLD
        return ProviderInstrument(
            provider_symbol=f"{coin}USDT",
            symbol=f"{coin}-USD",
            name=f"{coin} in US dollars" + (" (gold-backed token)" if gold else ""),
            exchange_code="BINANCE",
            exchange_name="Binance",
            currency="USD",
            instrument_type=InstrumentType.COMMODITY if gold else InstrumentType.CRYPTO,
            timezone="UTC",
        )

    def _check(self, response) -> None:
        if response.status_code != 200:
            raise ProviderError(
                f"Binance returned status {response.status_code}",
                details={"provider": self.key, "status": response.status_code},
            )

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        cursor = int(dt.datetime.combine(start, dt.time(), tzinfo=UTC).timestamp() * 1000)
        stop = int(dt.datetime.combine(end, dt.time.max, tzinfo=UTC).timestamp() * 1000)
        out: list[Row] = []
        while cursor <= stop:
            response = self._client.get(
                self._KLINES,
                params={"symbol": symbol, "interval": "1d", "limit": 1000,
                        "startTime": cursor, "endTime": stop},
            )
            self._check(response)
            page = response.json()
            for item in page:
                open_, high, low, close = (_number(v) for v in item[1:5])
                if open_ and high and low and close:
                    day = dt.datetime.fromtimestamp(item[0] / 1000, tz=UTC).date()
                    volume = _number(item[5]) or decimal.Decimal(0)
                    out.append(Row(day, open_, high, low, close, volume))
            if len(page) < 1000:
                break
            cursor = page[-1][0] + 86_400_000
        return out


class EcbProvider(_DailyProvider):
    capabilities = ECB
    base_url = "https://www.ecb.europa.eu"
    lag = dt.timedelta(hours=1)
    probe = "EURUSD"
    _FILE = "/stats/eurofxref/eurofxref-hist.zip"

    def _table(self) -> tuple[list[str], list[list[str]]]:
        with zipfile.ZipFile(io.BytesIO(self._download(self._FILE))) as archive:
            text = archive.read(archive.namelist()[0]).decode()
        header, *rows = csv.reader(io.StringIO(text))
        return [h.strip() for h in header], rows

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        pair = "".join(ch for ch in symbol.upper() if ch.isalpha())
        base, quote = pair[:3], pair[3:]
        if len(pair) != 6 or base == quote:
            return None
        header, rows = self._table()
        latest = dict(zip(header, rows[0], strict=False)) | {"EUR": "1"}
        # A currency that has been retired still has a column, without a rate.
        if not (_number(latest.get(base)) and _number(latest.get(quote))):
            return None
        return ProviderInstrument(
            provider_symbol=pair,
            symbol=pair,
            name=f"{base} in {quote}",
            exchange_code="ECB",
            exchange_name="European Central Bank",
            currency=quote,
            instrument_type=InstrumentType.CURRENCY,
            timezone="Europe/Berlin",
        )

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        base, quote = symbol[:3], symbol[3:]
        header, rows = self._table()
        out = []
        for raw in rows:
            day = dt.date.fromisoformat(raw[0])
            if not start <= day <= end:
                continue
            rates = dict(zip(header, raw, strict=False)) | {"EUR": "1"}
            top, bottom = _number(rates.get(quote)), _number(rates.get(base))
            if top and bottom:
                # Eight significant figures: more than either rate carries.
                value = decimal.Context(prec=8).divide(top, bottom)
                out.append(Row(day, value, value, value, value))
        return out


class CboeProvider(_DailyProvider):
    capabilities = CBOE
    base_url = "https://cdn.cboe.com"
    lag = dt.timedelta(hours=8)
    probe = "VIX"
    batch_note = "price index: dividends are not included on either basis"
    SERIES = {
        "VIX": "Cboe Volatility Index (S&P 500)",
        "VIX3M": "Cboe 3-Month Volatility Index (S&P 500)",
        "VXD": "Cboe DJIA Volatility Index",
        "RVX": "Cboe Russell 2000 Volatility Index",
        "GVZ": "Cboe Gold Volatility Index",
        "OVX": "Cboe Crude Oil Volatility Index",
        "SPX": "S&P 500",
        "DJX": "Dow Jones Industrial Average / 100",
        "RUT": "Russell 2000",
    }

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        code = symbol.upper().lstrip("^")
        if code not in self.SERIES:
            return None
        return ProviderInstrument(
            provider_symbol=code,
            symbol=code,
            name=self.SERIES[code],
            exchange_code="XCBO",
            mic="XCBO",
            exchange_name="Cboe",
            currency="USD",
            instrument_type=InstrumentType.INDEX,
            country="US",
            timezone="America/New_York",
        )

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        text = self._download(
            f"/api/global/us_indices/daily_prices/{symbol}_History.csv"
        ).decode()
        out = []
        for raw in csv.DictReader(io.StringIO(text)):
            row = {k.strip().upper(): v for k, v in raw.items() if k}
            close = _number(row.get("CLOSE") or row.get(symbol))
            if close is None:
                continue
            day = dt.datetime.strptime(row["DATE"].strip(), "%m/%d/%Y").date()
            open_, high, low = (_number(row.get(k)) or close for k in ("OPEN", "HIGH", "LOW"))
            out.append(Row(day, open_, max(high, open_, close), min(low, open_, close), close))
        return out


class EiaProvider(_DailyProvider):
    capabilities = EIA
    base_url = "https://raw.githubusercontent.com"
    lag = dt.timedelta(days=4)
    probe = "BRENT"
    SERIES = {
        "BRENT": ("Brent crude oil, US dollars a barrel", "oil-prices/main/data/brent-daily.csv"),
        "WTI": ("WTI crude oil, US dollars a barrel", "oil-prices/main/data/wti-daily.csv"),
        "NATGAS": (
            "Henry Hub natural gas, US dollars per million BTU",
            "natural-gas/main/data/daily.csv",
        ),
    }

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        code = symbol.upper()
        if code not in self.SERIES:
            return None
        return ProviderInstrument(
            provider_symbol=code,
            symbol=code,
            name=self.SERIES[code][0],
            exchange_code="EIA",
            exchange_name="US spot market (EIA)",
            currency="USD",
            instrument_type=InstrumentType.COMMODITY,
            country="US",
            timezone="America/New_York",
        )

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        text = self._download(f"/datasets/{self.SERIES[symbol][1]}").decode()
        out = []
        for raw in csv.DictReader(io.StringIO(text)):
            # WTI settled below zero on 2020-04-20. No percentage move exists
            # across that, so the day is left out.
            price = _number(raw.get("Price"))
            if price is not None:
                out.append(Row(dt.date.fromisoformat(raw["Date"]), price, price, price, price))
        return out


OPEN_DATA_PROVIDERS: tuple[type[_DailyProvider], ...] = (
    BinanceProvider, EcbProvider, CboeProvider, EiaProvider,
)
