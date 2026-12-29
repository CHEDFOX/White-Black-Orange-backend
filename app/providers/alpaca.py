"""Alpaca: US shares and funds, live and past, with a free key.

History comes from every US exchange and may be read once it is fifteen minutes
old. The live price on the free plan is the last trade on one exchange, IEX: it
is current, but it misses the trades made elsewhere, so its volume is left out.

For the account holder's own use only.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from urllib.parse import quote
from zoneinfo import ZoneInfo

from app.core.calendars import get_calendar
from app.core.config import settings
from app.core.errors import ProviderError, UnsupportedError
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import AdjustmentBasis, InstrumentType
from app.providers.base import ProviderBar, ProviderInstrument, ProviderQuote
from app.providers.http import ProviderHttpClient
from app.providers.open_data import Row, _capabilities, _DailyProvider, _number

ALPACA = _capabilities(
    "alpaca", "Alpaca market data", {InstrumentType.EQUITY, InstrumentType.ETF},
    licence="Free with a key, for your own non-commercial use. Alpaca does not allow its "
    "prices to be passed on to other people.",
    attribution="US market prices from Alpaca.",
    caveats=(
        "The live price is the last trade on one exchange, IEX, not on the whole market.",
        "History starts in 2016.",
    ),
)

_NEW_YORK = ZoneInfo("America/New_York")
_CALENDARS = {
    "NASDAQ": "XNAS", "NYSE": "XNYS", "ARCA": "ARCX", "NYSEARCA": "ARCX", "AMEX": "XASE",
    "BATS": "BATS",
}
# Alpaca does not say which of its symbols are funds; their names nearly always do.
_FUND = re.compile(r"\b(ETF|ETN|FUND|SPDR|ISHARES)\b", re.IGNORECASE)
_ADJUSTED = {AdjustmentBasis.RAW: "raw", AdjustmentBasis.TOTAL_RETURN: "all"}
# Newer prices from all exchanges need a paid plan.
_FREE_AFTER = dt.timedelta(minutes=16)
_KEEP = 12 * 3600


class AlpacaProvider(_DailyProvider):
    capabilities = ALPACA
    base_url = "https://data.alpaca.markets"
    lag = dt.timedelta(minutes=30)
    probe = "AAPL"
    # Alpaca allows 200. The rest is left for other programs on the same key.
    calls_per_minute = 150

    def __init__(
        self, client: ProviderHttpClient | None = None, assets: ProviderHttpClient | None = None
    ) -> None:
        super().__init__(client)
        self._assets = assets or client or ProviderHttpClient(
            base_url=settings.alpaca_trading_url,
            provider_key=f"{self.key}_assets",
            headers={"User-Agent": "StockIntelligencePlatform/0.1", **self._key_header()},
            rate_limit_per_minute=60,
        )
        self._known: dict[str, tuple[float, ProviderInstrument | None]] = {}

    def lists_all(self, symbol: str) -> bool:
        """Alpaca lists every US share, so one it does not know is not a US share."""
        return True

    def _key_header(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": settings.alpaca_api_key_id or "",
            "APCA-API-SECRET-KEY": settings.alpaca_api_secret_key or "",
        }

    def _ask(
        self, client: ProviderHttpClient, path: str, params: dict | None = None
    ) -> dict | None:
        """The answer, or None when Alpaca does not have it."""
        response = client.get(path, params=params)
        if response.status_code == 200:
            return response.json()
        if response.status_code in (404, 422):
            return None
        refused = response.status_code in (401, 403)
        raise ProviderError(
            "Alpaca did not accept the key" if refused
            else f"Alpaca returned status {response.status_code}",
            details={"provider": self.key, "status": response.status_code},
        )

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        # Share classes: BRK-B here, BRK.B there.
        ticker = symbol.upper().replace("-", ".")
        held = self._known.get(ticker)
        if held and time.monotonic() - held[0] < _KEEP:
            return held[1]
        asset = self._ask(self._assets, f"/v2/assets/{quote(ticker, safe='')}")
        found = None
        if asset and asset["class"] == "us_equity" and asset["status"] == "active":
            if asset["exchange"] not in _CALENDARS:
                raise UnsupportedError(
                    f"Alpaca's free plan has no prices for {ticker}, which trades on "
                    f"{asset['exchange']}"
                )
            venue = _CALENDARS[asset["exchange"]]
            fund = _FUND.search(asset["name"])
            found = ProviderInstrument(
                provider_symbol=asset["symbol"],
                symbol=asset["symbol"].replace(".", "-"),
                name=asset["name"].strip(),
                exchange_code=venue,
                mic=venue,
                exchange_name=asset["exchange"],
                currency="USD",
                country="US",
                instrument_type=InstrumentType.ETF if fund else InstrumentType.EQUITY,
                timezone="America/New_York",
            )
        if len(self._known) > 5000:
            self._known.clear()
        self._known[ticker] = (time.monotonic(), found)
        return found

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        return self._rows_on(AdjustmentBasis.RAW, symbol, start, end)

    def _rows_on(self, basis: str, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        newest = now_utc() - _FREE_AFTER
        stop = min(newest, dt.datetime.combine(end, dt.time(23, 59), tzinfo=_NEW_YORK))
        params = {
            "timeframe": "1Day", "start": start.isoformat(),
            "end": stop.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "adjustment": _ADJUSTED[AdjustmentBasis(basis)], "feed": "sip", "limit": 10000,
        }
        out: list[Row] = []
        while True:
            page = self._ask(self._client, f"/v2/stocks/{quote(symbol)}/bars", params) or {}
            for bar in page.get("bars") or []:
                open_, high, low, close = (_number(str(bar[k])) for k in "ohlc")
                if open_ and high and low and close:
                    out.append(Row(
                        _day(bar["t"]), open_, max(high, open_, close), min(low, open_, close),
                        close, _number(str(bar["v"])),
                    ))
            if not page.get("next_page_token"):
                return out
            params = {**params, "page_token": page["next_page_token"]}

    def fetch_quote(self, symbol: str) -> ProviderQuote | None:
        found = self.resolve_instrument(symbol)
        if found is None:
            return None
        path = f"/v2/stocks/{quote(found.provider_symbol)}/snapshot"
        seen = self._ask(self._client, path, {"feed": "iex"}) or {}
        trade, today, before = (seen.get(k) for k in ("latestTrade", "dailyBar", "prevDailyBar"))
        last = _number(str(trade["p"])) if trade else None
        if last is None:
            return None
        assert trade is not None
        at = _moment(trade["t"])
        now = now_utc()
        day = None
        if today and _day(today["t"]) != at.astimezone(_NEW_YORK).date():
            # Traded before the day's first bar: the newest bar is the day before.
            today, before = None, today
        session = get_calendar(found.exchange_code).session(at.astimezone(_NEW_YORK).date())
        open_, high, low = (_number(str(today[k])) if today else None for k in "ohl")
        if session and open_ and high and low:
            day = ProviderBar(
                event_time=session.open_utc, bar_close_time=session.close_utc, open=open_,
                high=max(high, last), low=min(low, last), close=last, volume=None,
                currency="USD", resolution="1d", is_partial=now < session.close_utc,
            )
        return ProviderQuote(
            event_time=min(at, now), currency="USD", last=last, is_delayed=False, delay_minutes=0,
            previous_close=_number(str(before["c"])) if before else None,
            market_open=bool(session and session.open_utc <= now < session.close_utc), day=day,
        )

    def close(self) -> None:
        super().close()
        self._assets.close()


def _moment(text: str) -> dt.datetime:
    """Alpaca writes nanoseconds, which Python cuts to microseconds."""
    return dt.datetime.fromisoformat(text).astimezone(UTC)


def _day(text: str) -> dt.date:
    """A daily bar is stamped at midnight in New York."""
    return _moment(text).astimezone(_NEW_YORK).date()
