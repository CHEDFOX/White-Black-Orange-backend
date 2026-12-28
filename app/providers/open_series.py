"""What markets depend on and what crowds are doing, from public sources.

=========  =========================================  ===========================
key        serves                                     from
=========  =========================================  ===========================
treasury   US interest rates, nominal and real        US Treasury daily curves
cftc       how speculators are positioned             CFTC Commitments of Traders
finra      short interest in US stocks                FINRA, twice a month
cboe_pc    equity put/call ratio                      Cboe daily statistics
crypto_fg  crypto Fear & Greed index                  alternative.me
okx        funding rates of perpetual futures         OKX
=========  =========================================  ===========================

They fill ``economic_series`` beside FRED's, so everything downstream reads them
point in time. None publishes revision history, and each spec states how long
after the event its number could have been known. That delay errs late.
"""

from __future__ import annotations

import abc
import csv
import datetime as dt
import decimal
import io
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

from app.core.errors import ProviderError, UnsupportedError
from app.core.timeutil import UTC, now_utc
from app.providers.base import ProviderCapabilities
from app.providers.fred import MacroObservation, MacroSeriesSpec
from app.providers.http import ProviderHttpClient

Value = tuple[dt.date, decimal.Decimal]


def _decimal(raw: object) -> decimal.Decimal | None:
    try:
        value = decimal.Decimal(str(raw).strip())
    except decimal.InvalidOperation:
        return None
    return value if value.is_finite() else None


def _day(text: str) -> dt.date:
    return dt.date.fromisoformat(text[:10])


def _capabilities(
    key: str, name: str, licence: str, attribution: str,
    caveats: tuple[str, ...] = (), *, redistribution: bool = False,
) -> ProviderCapabilities:
    return ProviderCapabilities(
        provider_key=key,
        display_name=name,
        kinds=frozenset({"macro"}),
        resolutions=frozenset({"1d"}),
        adjustment_bases=frozenset(),
        instrument_types=frozenset(),
        exchanges=None,
        max_history=None,
        official_api=True,
        redistribution_allowed=redistribution,
        attribution_text=attribution,
        licence_summary=licence,
        caveats=caveats,
    )


class SeriesProvider(abc.ABC):
    """Same surface as ``FredProvider``, so ``ingest_series`` serves both."""

    capabilities: ProviderCapabilities
    base_url: str
    has_vintages = False
    headers: dict[str, str] = {}

    def __init__(self, client: ProviderHttpClient | None = None) -> None:
        self._client = client or ProviderHttpClient(
            base_url=self.base_url,
            provider_key=self.key,
            headers={"User-Agent": "StockIntelligencePlatform/0.1", "Accept": "*/*"}
            | self.headers,
            rate_limit_per_minute=600,
            timeout=30.0,
        )

    @property
    def key(self) -> str:
        return self.capabilities.provider_key

    @abc.abstractmethod
    def find(self, code: str) -> MacroSeriesSpec | None:
        """The series behind ``code``; None when this source does not have it."""

    @abc.abstractmethod
    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        """Dated values, any order. May include days outside the window."""

    def series_spec(self, code: str) -> MacroSeriesSpec:
        spec = self.find(code.upper())
        if spec is None:
            raise UnsupportedError(f"{self.key} has no series {code!r}")
        return spec

    def fetch_observations(
        self, code: str, *, start: dt.date | None = None, end: dt.date | None = None
    ) -> list[MacroObservation]:
        spec = self.series_spec(code)
        today = now_utc().date()
        start, end = start or today - dt.timedelta(days=1500), end or today
        lag = dt.timedelta(days=spec.typical_publication_lag_days)
        values = {d: v for d, v in self._values(spec.code, start, end) if start <= d <= end}
        out = []
        for day, value in sorted(values.items()):
            moment = dt.datetime.combine(day, dt.time(), tzinfo=UTC)
            out.append(
                MacroObservation(
                    series_code=spec.code,
                    event_time=moment,
                    value=value,
                    unit=spec.unit,
                    published_at=None,
                    available_at=moment + lag,
                    publication_known=False,
                )
            )
        return out

    def _checked(self, response, what: str):
        if response.status_code != 200:
            raise ProviderError(
                f"{self.capabilities.display_name} returned status "
                f"{response.status_code} for {what}",
                details={"provider": self.key, "status": response.status_code},
            )
        return response

    def close(self) -> None:
        self._client.close()


class TreasuryProvider(SeriesProvider):
    capabilities = _capabilities(
        "treasury", "US Treasury yield curves",
        "US government work in the public domain.", "Source: US Department of the Treasury.",
        redistribution=True,
    )
    base_url = "https://home.treasury.gov"
    _CURVE, _REAL = "daily_treasury_yield_curve", "daily_treasury_real_yield_curve"
    SERIES = {
        "UST3M": (_CURVE, "3 MO", "US 3-month interest rate"),
        "UST2Y": (_CURVE, "2 YR", "US 2-year interest rate"),
        "UST10Y": (_CURVE, "10 YR", "US 10-year interest rate"),
        "TIPS10Y": (_REAL, "10 YR", "US 10-year interest rate after inflation"),
    }

    def find(self, code: str) -> MacroSeriesSpec | None:
        if code not in self.SERIES:
            return None
        return MacroSeriesSpec(
            code, self.SERIES[code][2], "daily", "percent", "interest_rates", 1
        )

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        curve, column, _ = self.SERIES[code]
        for year in range(start.year, end.year + 1):
            path = (
                "/resource-center/data-chart-center/interest-rates/"
                f"daily-treasury-rates.csv/{year}/all"
            )
            reply = self._checked(
                self._client.get(
                    path,
                    params={"type": curve, "field_tdr_date_value": str(year),
                            "page": "", "_format": "csv"},
                ),
                f"{curve} {year}",
            )
            for raw in csv.DictReader(io.StringIO(reply.content.decode("utf-8-sig"))):
                row = {k.strip().upper(): v for k, v in raw.items() if k}
                value = _decimal(row.get(column))
                if value is not None:
                    yield dt.datetime.strptime(row["DATE"], "%m/%d/%Y").date(), value


class CftcProvider(SeriesProvider):
    capabilities = _capabilities(
        "cftc", "CFTC Commitments of Traders",
        "US government work in the public domain.",
        "Source: US Commodity Futures Trading Commission.",
        ("Counted on a Tuesday and published that Friday, so it is always days old.",),
        redistribution=True,
    )
    base_url = "https://publicreporting.cftc.gov"
    CONTRACTS = {
        "SPX": ("13874A", "S&P 500"), "NDX": ("209742", "Nasdaq 100"),
        "VIX": ("1170E1", "VIX"), "BTC": ("133741", "Bitcoin"), "ETH": ("146021", "Ether"),
        "EUR": ("099741", "euro"), "JPY": ("097741", "yen"), "GBP": ("096742", "pound"),
        "CHF": ("092741", "Swiss franc"), "AUD": ("232741", "Australian dollar"),
        "CAD": ("090741", "Canadian dollar"), "NZD": ("112741", "New Zealand dollar"),
        "MXN": ("095741", "Mexican peso"), "GOLD": ("088691", "gold"),
        "SILVER": ("084691", "silver"), "WTI": ("067651", "crude oil"),
        "NATGAS": ("023651", "natural gas"),
    }

    def find(self, code: str) -> MacroSeriesSpec | None:
        contract = self.CONTRACTS.get(code.removeprefix("COT_"))
        if not code.startswith("COT_") or contract is None:
            return None
        return MacroSeriesSpec(
            code, f"Speculators' net position in {contract[1]} futures", "weekly",
            "percent_of_open_interest", "positioning", 4,
        )

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        contract = self.CONTRACTS[code.removeprefix("COT_")][0]
        day, held = "report_date_as_yyyy_mm_dd", "open_interest_all"
        long, short = "noncomm_positions_long_all", "noncomm_positions_short_all"
        reply = self._checked(
            self._client.get(
                "/resource/6dca-aqww.json",
                params={
                    "$select": f"{day},{held},{long},{short}",
                    "$where": f"cftc_contract_market_code='{contract}' "
                              f"AND {day}>='{start.isoformat()}'",
                    "$limit": "5000",
                },
            ),
            code,
        )
        for row in reply.json():
            total = _decimal(row.get(held))
            bought, sold = _decimal(row.get(long)), _decimal(row.get(short))
            if total and bought is not None and sold is not None:
                yield _day(row[day]), round((bought - sold) / total * 100, 4)


class FinraProvider(SeriesProvider):
    capabilities = _capabilities(
        "finra", "FINRA short interest",
        "Free to use; FINRA's terms restrict redistribution.", "Source: FINRA.",
        ("Counted twice a month and published about eight business days later.",),
    )
    base_url = "https://api.finra.org"
    headers = {"Accept": "application/json"}

    def find(self, code: str) -> MacroSeriesSpec | None:
        ticker = code.removeprefix("SHORT_")
        if not code.startswith("SHORT_") or not re.fullmatch(r"[A-Z]{1,5}([-.][A-Z])?", ticker):
            return None
        return MacroSeriesSpec(
            # Days to cover does not jump when a share splits; a share count does.
            code, f"Days of trading needed to buy back every {ticker} share sold short",
            "semimonthly", "days", "positioning", 13,
        )

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        ticker = code.removeprefix("SHORT_")
        reply = self._checked(
            self._client.post(
                "/data/group/otcMarket/name/consolidatedShortInterest",
                json={
                    "limit": 500,
                    "compareFilters": [
                        {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": ticker}
                    ],
                    "dateRangeFilters": [
                        {"fieldName": "settlementDate", "startDate": start.isoformat(),
                         "endDate": end.isoformat()}
                    ],
                },
            ),
            code,
        )
        for row in reply.json():
            value = _decimal(row.get("daysToCoverQuantity"))
            # A filter FINRA does not understand is ignored, not refused.
            if value is not None and row.get("symbolCode") == ticker:
                yield _day(row["settlementDate"]), value


class PutCallProvider(SeriesProvider):
    capabilities = _capabilities(
        "cboe_pc", "Cboe put/call ratio",
        "Published for personal use; showing Cboe data to others needs a licence.",
        "Options statistics from Cboe Global Markets.",
        ("One request per day of history, so it is filled by the nightly job.",),
    )
    base_url = "https://cdn.cboe.com"

    def find(self, code: str) -> MacroSeriesSpec | None:
        if code != "PUT_CALL":
            return None
        return MacroSeriesSpec(
            code, "Equity puts traded per call", "daily", "ratio", "options", 1
        )

    def _one(self, day: dt.date) -> Value | None:
        reply = self._client.get(
            f"/data/us/options/market_statistics/daily/{day.isoformat()}_daily_options"
        )
        if reply.status_code in (403, 404):
            return None  # A holiday has no file.
        for row in self._checked(reply, str(day)).json().get("ratios", ()):
            if row.get("name") == "EQUITY PUT/CALL RATIO":
                value = _decimal(row.get("value"))
                return (day, value) if value else None
        return None

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
        with ThreadPoolExecutor(6) as pool:
            found = pool.map(self._one, [d for d in days if d.weekday() < 5])
            yield from (v for v in found if v is not None)


class CryptoFearGreedProvider(SeriesProvider):
    capabilities = _capabilities(
        "crypto_fg", "Crypto Fear & Greed index",
        "Free to use, including commercially, when alternative.me is credited beside it.",
        "Crypto Fear & Greed index by alternative.me.", redistribution=True,
    )
    base_url = "https://api.alternative.me"

    def find(self, code: str) -> MacroSeriesSpec | None:
        if code != "CRYPTO_FNG":
            return None
        return MacroSeriesSpec(code, "Crypto Fear & Greed", "daily", "index", "sentiment", 1)

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        reply = self._checked(
            self._client.get("/fng/", params={"limit": "0", "format": "json"}), code
        )
        for row in reply.json()["data"]:
            value = _decimal(row["value"])
            if value is not None:
                yield dt.datetime.fromtimestamp(int(row["timestamp"]), tz=UTC).date(), value


class OkxFundingProvider(SeriesProvider):
    capabilities = _capabilities(
        "okx", "OKX funding rates",
        "Public market-data endpoint, subject to OKX's terms of use.", "Funding rates from OKX.",
        ("OKX keeps about three months of history.",),
    )
    base_url = "https://www.okx.com"

    def find(self, code: str) -> MacroSeriesSpec | None:
        coin = code.removeprefix("FUNDING_")
        if not code.startswith("FUNDING_") or not re.fullmatch(r"[A-Z0-9]{2,12}", coin):
            return None
        return MacroSeriesSpec(
            code, f"What {coin} buyers on borrowed money pay sellers, per day", "daily",
            "percent", "positioning", 1,
        )

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        coin, cursor, paid = code.removeprefix("FUNDING_"), "", []
        for _ in range(8):
            params = {"instId": f"{coin}-USDT-SWAP", "limit": "100"}
            if cursor:
                params["after"] = cursor
            page = self._checked(
                self._client.get("/api/v5/public/funding-rate-history", params=params), code
            ).json().get("data") or []
            for row in page:
                rate = _decimal(row["fundingRate"])
                moment = dt.datetime.fromtimestamp(int(row["fundingTime"]) / 1000, tz=UTC)
                if rate is not None:
                    paid.append((moment.date(), rate))
            if len(page) < 100 or paid[-1][0] < start:
                break
            cursor = page[-1]["fundingTime"]
        today = now_utc().date()
        for day, rows in groupby(sorted(paid), key=lambda r: r[0]):
            # Today's payments are not all in yet.
            if day < today:
                yield day, sum((r[1] for r in rows), decimal.Decimal(0)) * 100


class DefiLlamaProvider(SeriesProvider):
    capabilities = _capabilities(
        "defillama", "DefiLlama stablecoin supply",
        "Free public API; ask DefiLlama before showing it in a paid product.",
        "Stablecoin supply from DefiLlama.",
        ("Restated by the source when it adds a coin it had missed.",),
    )
    base_url = "https://stablecoins.llama.fi"

    def find(self, code: str) -> MacroSeriesSpec | None:
        if code != "STABLECOINS":
            return None
        return MacroSeriesSpec(
            code, "Dollars held in stablecoins, billions", "daily", "USD billions", "flows", 1
        )

    def _values(self, code: str, start: dt.date, end: dt.date) -> Iterable[Value]:
        reply = self._checked(self._client.get("/stablecoincharts/all"), code)
        today = now_utc().date()
        for row in reply.json():
            day = dt.datetime.fromtimestamp(int(row["date"]), tz=UTC).date()
            value = _decimal((row.get("totalCirculatingUSD") or {}).get("peggedUSD"))
            if value and day < today:
                yield day, round(value / 1_000_000_000, 4)


OPEN_SERIES_PROVIDERS: tuple[type[SeriesProvider], ...] = (
    TreasuryProvider, CftcProvider, FinraProvider, PutCallProvider,
    CryptoFearGreedProvider, OkxFundingProvider, DefiLlamaProvider,
)
