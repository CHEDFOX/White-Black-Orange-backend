"""Upstox: Indian shares, Indian indices and MCX futures, live and past, for free.

The one free official source for MCX. Upstox allows private use only: its usage
policy rules out showing the prices to other people, paid or not.

What it has is listed in a file per exchange, read once and kept for half a day.
MCX futures are listed only until they expire, so a contract's history is as
long as the contract has traded: about half a year for gold, less for the rest.
"""

from __future__ import annotations

import datetime as dt
import decimal
import gzip
import json
import threading
import time
from urllib.parse import quote
from zoneinfo import ZoneInfo

from app.core.calendars import get_calendar
from app.core.config import settings
from app.core.errors import ProviderError
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import InstrumentType
from app.providers.base import ProviderBar, ProviderInstrument, ProviderQuote
from app.providers.http import ProviderHttpClient
from app.providers.open_data import Row, _capabilities, _DailyProvider, _number

UPSTOX = _capabilities(
    "upstox", "Upstox market data",
    {InstrumentType.EQUITY, InstrumentType.ETF, InstrumentType.INDEX, InstrumentType.FUTURE},
    licence="Free, for your own private use. Upstox does not allow its prices to be shown to "
    "other people, whether they pay or not.",
    attribution="Indian market prices from Upstox.",
    caveats=(
        "Adjusted for splits and bonus shares; dividends are not included on either basis.",
        "An MCX contract has only its own history, about half a year at most.",
    ),
)

_INDIA = ZoneInfo("Asia/Kolkata")
_KEEP_LIST = 12 * 3600
# A contract about to expire is hardly traded: use the next one.
_ROLL = dt.timedelta(days=5)
# Shares and funds. The rest of the list is bonds, bills and rights.
_SHARES = {
    "NSE": frozenset({"EQ", "BE", "BZ", "SM", "ST", "IV", "RR"}),
    "BSE": frozenset({"A", "B", "E", "T", "X", "XT", "M", "MT", "Z", "P", "IF"}),
}
_CALENDARS = {"NSE": "XNSE", "BSE": "XBOM", "MCX": "MCX"}
_SUFFIXES = {"NS": "NSE", "BO": "BSE", "MCX": "MCX"}
# Our code for an index -> the exchange that publishes it and Upstox's key.
INDICES: dict[str, tuple[str, str]] = {
    "NSEI": ("NSE", "NSE_INDEX|Nifty 50"),
    "NSEBANK": ("NSE", "NSE_INDEX|Nifty Bank"),
    "CNXIT": ("NSE", "NSE_INDEX|Nifty IT"),
    "INDIAVIX": ("NSE", "NSE_INDEX|India VIX"),
    "BSESN": ("BSE", "BSE_INDEX|SENSEX"),
}


class UpstoxProvider(_DailyProvider):
    capabilities = UPSTOX
    base_url = "https://api.upstox.com"
    # The day's bar appears some hours after the close, and later for some shares.
    lag = dt.timedelta(hours=2)
    probe = "NSEI"
    batch_note = "prices are adjusted for splits and bonus shares, not for dividends"
    _LISTS = "https://assets.upstox.com"

    def __init__(
        self, client: ProviderHttpClient | None = None, lists: ProviderHttpClient | None = None
    ) -> None:
        super().__init__(client)
        self._list_client = lists or client or ProviderHttpClient(
            base_url=self._LISTS,
            provider_key=f"{self.key}_lists",
            headers={"User-Agent": "StockIntelligencePlatform/0.1"},
            rate_limit_per_minute=10,
            timeout=60.0,
        )
        self._listed: dict[str, tuple[float, dict[str, ProviderInstrument]]] = {}
        self._contracts: dict[str, list[tuple[dt.datetime, ProviderInstrument]]] = {}
        self._before: dict[tuple[str, dt.date], decimal.Decimal | None] = {}
        self._reading = threading.Lock()

    def _key_header(self) -> dict[str, str]:
        token = settings.upstox_analytics_token
        return {"Authorization": f"Bearer {token}"} if token else {}

    # --- what is listed -------------------------------------------------------

    def _list(self, exchange: str) -> dict[str, ProviderInstrument]:
        """Everything on an exchange, by ticker and by Upstox's own key."""
        with self._reading:
            held = self._listed.get(exchange)
            if held and time.monotonic() - held[0] < _KEEP_LIST:
                return held[1]
            path = f"/market-quote/instruments/exchange/{exchange}.json.gz"
            response = self._list_client.get(path)
            if response.status_code != 200:
                raise ProviderError(
                    f"Upstox returned status {response.status_code} for its {exchange} list",
                    details={"provider": self.key, "status": response.status_code},
                )
            rows = json.loads(gzip.decompress(response.content))
            out = self._futures(rows) if exchange == "MCX" else self._shares(exchange, rows)
            self._listed[exchange] = (time.monotonic(), out)
            return out

    def _shares(self, exchange: str, rows: list[dict]) -> dict[str, ProviderInstrument]:
        out: dict[str, ProviderInstrument] = {}
        suffix = next(s for s, e in _SUFFIXES.items() if e == exchange)
        for row in rows:
            if row["segment"] == f"{exchange}_INDEX":
                code = next((c for c, (_, k) in INDICES.items() if k == row["instrument_key"]), "")
                if code:
                    kind, symbol = InstrumentType.INDEX, code
                else:
                    continue
            elif row["segment"] == f"{exchange}_EQ" and row["instrument_type"] in _SHARES[exchange]:
                fund = row.get("isin", "").startswith("INF")
                kind = InstrumentType.ETF if fund else InstrumentType.EQUITY
                symbol = f"{row['trading_symbol'].upper()}.{suffix}"
            else:
                continue
            found = self._instrument(row, symbol, kind, row["name"])
            names = {symbol, found.provider_symbol}
            if exchange == "BSE" and kind != InstrumentType.INDEX:
                names.add(f"{row['exchange_token']}.{suffix}")  # 500325.BO
            for name in names:
                out.setdefault(name, found)
        return out

    def _futures(self, rows: list[dict]) -> dict[str, ProviderInstrument]:
        out: dict[str, ProviderInstrument] = {}
        contracts: dict[str, list[tuple[dt.datetime, ProviderInstrument]]] = {}
        for row in rows:
            if row["segment"] != "MCX_FO" or row["instrument_type"] != "FUT":
                continue
            expires = dt.datetime.fromtimestamp(row["expiry"] / 1000, tz=UTC)
            month = f"{expires.astimezone(_INDIA):%b%y}".upper()
            name = row["underlying_symbol"].upper()
            found = self._instrument(
                row, f"{name}-{month}.MCX", InstrumentType.FUTURE,
                f"MCX {row['trading_symbol'].title()}",
            )
            out[found.symbol] = out[found.provider_symbol] = found
            contracts.setdefault(name, []).append((expires, found))
        for listed in contracts.values():
            listed.sort(key=lambda c: c[0])
        self._contracts = contracts
        return out

    @staticmethod
    def _instrument(row: dict, symbol: str, kind: str, name: str) -> ProviderInstrument:
        exchange = row["exchange"]
        calendar = _CALENDARS[exchange]
        return ProviderInstrument(
            provider_symbol=row["instrument_key"],
            symbol=symbol,
            name=name.strip(),
            exchange_code=calendar,
            mic=calendar if len(calendar) == 4 else None,
            exchange_name=exchange,
            currency="INR",
            country="IN",
            instrument_type=kind,
            isin=row.get("isin"),
            timezone="Asia/Kolkata",
        )

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        """``RELIANCE.NS``, ``500325.BO``, ``NSEI``, ``GOLD.MCX`` or Upstox's own key."""
        if "|" in symbol:
            exchange = symbol.partition("_")[0]
        elif symbol in INDICES:
            exchange = INDICES[symbol][0]
        else:
            exchange = _SUFFIXES.get(symbol.rpartition(".")[2], "")
        if exchange not in _CALENDARS:
            return None
        found = self._list(exchange).get(symbol)
        if found is None and exchange == "MCX":
            soon = now_utc() + _ROLL
            traded = self._contracts.get(symbol.removesuffix(".MCX"), [])
            return next((c for expires, c in traded if expires > soon), None)
        return found

    def lists_all(self, symbol: str) -> bool:
        """Every share on NSE and BSE and every MCX future is listed, not every index."""
        return symbol.rpartition(".")[2] in _SUFFIXES

    def listed(self, exchange: str) -> list[ProviderInstrument]:
        """Everything on NSE, BSE or MCX that is a share, a fund or a future."""
        return list({i.provider_symbol: i for i in self._list(exchange).values()}.values())

    # --- prices ---------------------------------------------------------------

    def _candles(self, path: str) -> list[list]:
        response = self._client.get(f"/v3/historical-candle/{path}")
        if response.status_code != 200:
            raise ProviderError(
                f"Upstox returned status {response.status_code}",
                details={"provider": self.key, "status": response.status_code},
            )
        return response.json()["data"]["candles"]

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        out: list[Row] = []
        # One answer spans ten years at most.
        while start <= end:
            stop = min(end, start + dt.timedelta(days=3650))
            for item in self._candles(f"{quote(symbol)}/days/1/{stop}/{start}"):
                open_, high, low, close = (_number(str(v)) for v in item[1:5])
                if open_ and high and low and close:
                    out.append(Row(
                        dt.date.fromisoformat(item[0][:10]), open_,
                        max(high, open_, close), min(low, open_, close), close,
                        decimal.Decimal(str(item[5])),
                    ))
            start = stop + dt.timedelta(days=1)
        return out

    def daily(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        return self._rows(symbol, start, end)

    def fetch_quote(self, symbol: str) -> ProviderQuote | None:
        """From today's one-minute candles; after hours, from the last finished day."""
        found = self.resolve_instrument(symbol)
        if found is None:
            return None
        calendar = get_calendar(found.exchange_code)
        minutes = sorted(
            self._candles(f"intraday/{quote(symbol)}/minutes/1"), key=lambda c: c[0]
        )
        now = now_utc()
        today = now.astimezone(_INDIA).date()
        if minutes:
            opened, last = _number(str(minutes[0][1])), _number(str(minutes[-1][4]))
            highs = [_number(str(c[2])) for c in minutes]
            lows = [_number(str(c[3])) for c in minutes]
            high, low = max(v for v in highs if v), min(v for v in lows if v)
            volume = sum((decimal.Decimal(str(c[5])) for c in minutes), decimal.Decimal(0))
            day = dt.date.fromisoformat(minutes[-1][0][:10])
            at = min(now, dt.datetime.fromisoformat(minutes[-1][0]) + dt.timedelta(minutes=1))
            before = self._close_before(symbol, day)
        else:
            days = sorted(self._rows(symbol, today - dt.timedelta(days=14), today))
            if not days:
                return None
            newest = days[-1]
            day, opened, high, low, last = newest[:5]
            volume = newest.volume or decimal.Decimal(0)
            at = _at(day, calendar.close_time)
            before = days[-2].close if len(days) > 1 else None
        if opened is None or last is None:
            return None
        starts, ends = _at(day, calendar.open_time), _at(day, calendar.close_time)
        return ProviderQuote(
            event_time=at.astimezone(UTC), currency="INR", last=last,
            # Upstox does not publish a delay for these, so none is claimed.
            is_delayed=True, delay_minutes=None, previous_close=before,
            market_open=bool(minutes) and starts <= now < ends,
            day=ProviderBar(
                event_time=starts, bar_close_time=ends, open=opened,
                high=max(high, opened, last), low=min(low, opened, last), close=last,
                volume=volume, currency="INR", resolution="1d", is_partial=now < ends,
            ),
        )

    def _close_before(self, symbol: str, day: dt.date) -> decimal.Decimal | None:
        key = (symbol, day)
        if key not in self._before:
            days = sorted(self._rows(symbol, day - dt.timedelta(days=14), day))
            earlier = [row.close for row in days if row.day < day]
            if len(self._before) > 5000:
                self._before.clear()
            self._before[key] = earlier[-1] if earlier else None
        return self._before[key]


def _at(day: dt.date, clock: dt.time) -> dt.datetime:
    return dt.datetime.combine(day, clock, tzinfo=_INDIA).astimezone(UTC)
