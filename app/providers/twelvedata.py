"""Twelve Data: live currencies, and US shares as a second choice, with a free key.

The free key allows 8 calls a minute and 800 a day, so its prices are held for a
minute, and it is asked only where a source without such limits has no answer.

For the account holder's own use only.
"""

from __future__ import annotations

import datetime as dt
import threading
import time

from app.core.calendars import get_calendar
from app.core.config import settings
from app.core.errors import ProviderError, ProviderRateLimitError, UnsupportedError
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import AdjustmentBasis, InstrumentType
from app.providers.base import ProviderBar, ProviderInstrument, ProviderQuote
from app.providers.http import ProviderHttpClient
from app.providers.open_data import Row, _capabilities, _DailyProvider, _number

TWELVEDATA = _capabilities(
    "twelvedata", "Twelve Data",
    {InstrumentType.CURRENCY, InstrumentType.EQUITY, InstrumentType.ETF},
    licence="Free with a key, for your own use: a chart only you see is allowed. Showing the "
    "prices to other people needs a business plan.",
    attribution="Prices from Twelve Data.",
    caveats=(
        "The free key allows 8 calls a minute and 800 a day.",
        "A currency has no single exchange: this is Twelve Data's own rate.",
    ),
)

_KEEP_LIST = 12 * 3600
# The allowance comes back at the start of each minute.
_QUIET_SECONDS = 60
_ADJUSTED = {AdjustmentBasis.RAW: "none", AdjustmentBasis.TOTAL_RETURN: "all"}
_CALENDARS = {
    "XNYS": "XNYS", "ARCX": "ARCX", "XASE": "XASE", "BATS": "BATS",
    # Nasdaq's three tiers.
    "XNGS": "XNAS", "XNMS": "XNAS", "XNCM": "XNAS", "XNAS": "XNAS",
}


class TwelveDataProvider(_DailyProvider):
    capabilities = TWELVEDATA
    base_url = "https://api.twelvedata.com"
    lag = dt.timedelta(hours=1)
    probe = "EUR/USD"
    # One price watched all day would otherwise use up the day's calls in two hours.
    hold_seconds = 60.0

    def __init__(self, client: ProviderHttpClient | None = None) -> None:
        super().__init__(client or ProviderHttpClient(
            base_url=self.base_url,
            provider_key=self.key,
            headers={"User-Agent": "StockIntelligencePlatform/0.1", **self._key_header()},
            rate_limit_per_minute=8,
            # Asking again only spends more of the allowance, and nobody waits a minute.
            max_retries=0,
            max_wait_seconds=5.0,
        ))
        self._quiet_until = float("-inf")
        self._pairs: tuple[float, dict[str, str]] | None = None
        self._shares: dict[str, tuple[float, ProviderInstrument | None]] = {}
        self._reading = threading.Lock()

    def _key_header(self) -> dict[str, str]:
        return {"Authorization": f"apikey {settings.twelvedata_api_key}"}

    def _ask(self, path: str, params: dict | None = None) -> dict | None:
        """The answer, or None when Twelve Data does not have it."""
        if time.monotonic() < self._quiet_until:
            raise ProviderRateLimitError(
                "Twelve Data's free allowance is used up for now", details={"provider": self.key}
            )
        try:
            response = self._client.get(path, params=params)
            body = response.json()
            # An error can come with status 200 and its real code inside.
            code = body.get("code", 200) if body.get("status") == "error" else 200
            code = code if response.status_code == 200 else response.status_code
            if code == 429:
                raise ProviderRateLimitError(
                    "Twelve Data's free allowance is used up for now",
                    details={"provider": self.key},
                )
        except ProviderRateLimitError:
            self._quiet_until = time.monotonic() + _QUIET_SECONDS
            raise
        except ValueError as exc:
            raise ProviderError(
                f"Twelve Data's answer could not be read (status {response.status_code})",
                details={"provider": self.key, "status": response.status_code},
            ) from exc
        if code == 200:
            return body
        if code in (400, 404):
            return None
        if code == 403:
            raise UnsupportedError("Twelve Data's free plan does not include this")
        raise ProviderError(
            "Twelve Data did not accept the key" if code == 401
            else f"Twelve Data returned status {code}",
            details={"provider": self.key, "status": code},
        )

    # --- what it has ----------------------------------------------------------

    def _pair_names(self) -> dict[str, str]:
        with self._reading:
            if self._pairs is None or time.monotonic() - self._pairs[0] >= _KEEP_LIST:
                rows = (self._ask("/forex_pairs") or {}).get("data", [])
                self._pairs = (time.monotonic(), {
                    r["symbol"]: f"{r['currency_base']} in {r['currency_quote']}" for r in rows
                })
            return self._pairs[1]

    def resolve_instrument(
        self, symbol: str, *, exchange_hint: str | None = None
    ) -> ProviderInstrument | None:
        """``USD/AED`` is a pair; anything else is a US share or fund."""
        text = symbol.upper()
        if "/" in text:
            name = self._pair_names().get(text)
            return ProviderInstrument(
                provider_symbol=text,
                symbol=text.replace("/", ""),
                name=name,
                exchange_code="CCY",
                currency=text[-3:],
                instrument_type=InstrumentType.CURRENCY,
                timezone="Europe/London",
            ) if name else None
        ticker = text.replace("-", ".")
        held = self._shares.get(ticker)
        if held and time.monotonic() - held[0] < _KEEP_LIST:
            return held[1]
        found = None
        for path, kind in (("/stocks", InstrumentType.EQUITY), ("/etf", InstrumentType.ETF)):
            answer = self._ask(path, {"symbol": ticker, "country": "United States"}) or {}
            row = next((r for r in answer.get("data", []) if r["mic_code"] in _CALENDARS), None)
            if row:
                venue = _CALENDARS[row["mic_code"]]
                found = ProviderInstrument(
                    provider_symbol=row["symbol"],
                    symbol=row["symbol"].replace(".", "-"),
                    name=row["name"],
                    exchange_code=venue,
                    mic=venue,
                    exchange_name=row["exchange"],
                    currency="USD",
                    country="US",
                    instrument_type=kind,
                    timezone="America/New_York",
                )
                break
        if len(self._shares) > 5000:
            self._shares.clear()
        self._shares[ticker] = (time.monotonic(), found)
        return found

    # --- prices ---------------------------------------------------------------

    def _rows(self, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        return self._rows_on(AdjustmentBasis.RAW, symbol, start, end)

    def _rows_on(self, basis: str, symbol: str, start: dt.date, end: dt.date) -> list[Row]:
        params: dict = {
            "symbol": symbol, "interval": "1day", "start_date": start.isoformat(),
            # The day after, because the end is left out.
            "end_date": (end + dt.timedelta(days=1)).isoformat(), "outputsize": 5000,
        }
        pair = "/" in symbol
        if not pair:
            params["adjust"] = _ADJUSTED[AdjustmentBasis(basis)]
        calendar = get_calendar("CCY" if pair else "XNYS")
        out: list[Row] = []
        for item in (self._ask("/time_series", params) or {}).get("values", []):
            day = dt.date.fromisoformat(item["datetime"][:10])
            open_, high, low, close = (
                _number(item[k]) for k in ("open", "high", "low", "close")
            )
            # It also has a few thin weekend days, on which no bank deals.
            if open_ and high and low and close and calendar.is_trading_day(day):
                out.append(Row(
                    day, open_, max(high, open_, close), min(low, open_, close), close,
                    _number(item.get("volume")),
                ))
        return out

    def fetch_quote(self, symbol: str) -> ProviderQuote | None:
        found = self.resolve_instrument(symbol)
        seen = self._ask("/quote", {"symbol": found.provider_symbol}) if found else None
        if found is None or seen is None:
            return None
        open_, high, low, last, before = (
            _number(seen.get(k)) for k in ("open", "high", "low", "close", "previous_close")
        )
        if last is None:
            return None
        now = now_utc()
        at = dt.datetime.fromtimestamp(seen.get("last_quote_at") or seen["timestamp"], tz=UTC)
        session = get_calendar(found.exchange_code).session(
            dt.date.fromisoformat(seen["datetime"][:10])
        )
        day = None
        # A currency's next day begins in Asia, before it does in London.
        if session and session.open_utc <= now and open_ and high and low:
            day = ProviderBar(
                event_time=session.open_utc, bar_close_time=session.close_utc, open=open_,
                high=max(high, last), low=min(low, last), close=last,
                # Counted on one venue only, so it says little about the day.
                volume=None, currency=found.currency, resolution="1d",
                is_partial=now < session.close_utc,
            )
        return ProviderQuote(
            event_time=min(at, now), currency=found.currency, last=last, is_delayed=False,
            delay_minutes=0, previous_close=before, market_open=seen.get("is_market_open"),
            day=day,
        )
