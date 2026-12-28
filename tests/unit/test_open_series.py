"""Published series: right numbers, right company, and known only when published."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import pytest

from app.core.errors import ProviderError, UnsupportedError
from app.core.timeutil import UTC
from app.providers import open_series as s
from tests.unit.test_open_data import Client, Reply


def answer(payload, status=200):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return Client(lambda *_: Reply(body, status))


class PostClient(Client):
    def post(self, path, *, json):
        self.asked.append((path, json))
        return self.answer(path, json)


def test_treasury_reads_the_right_maturity():
    page = b'Date,"3 Mo","2 Yr","10 Yr"\n03/05/2024,5.38,4.55,4.13\n03/04/2024,5.40,4.61,N/A\n'
    found = s.TreasuryProvider(answer(page)).fetch_observations(
        "UST10Y", start=dt.date(2024, 3, 1), end=dt.date(2024, 3, 31)
    )
    assert [(o.event_time.date(), o.value) for o in found] == [(dt.date(2024, 3, 5), Decimal("4.13"))]
    assert found[0].available_at == dt.datetime(2024, 3, 6, tzinfo=UTC)


def test_positions_are_counted_on_tuesday_and_known_on_saturday():
    row = {"report_date_as_yyyy_mm_dd": "2024-03-05T00:00:00.000", "open_interest_all": "200",
           "noncomm_positions_long_all": "80", "noncomm_positions_short_all": "30"}
    found = s.CftcProvider(answer([row])).fetch_observations(
        "COT_GOLD", start=dt.date(2024, 3, 1), end=dt.date(2024, 3, 31)
    )
    assert found[0].value == 25
    assert found[0].available_at.date() == dt.date(2024, 3, 9)


def test_another_company_s_short_interest_is_never_taken():
    """FINRA ignores a filter it does not like and sends the first rows it has."""
    rows = [
        {"symbolCode": "A", "settlementDate": "2024-03-15", "daysToCoverQuantity": 9.9},
        {"symbolCode": "AAPL", "settlementDate": "2024-03-15", "daysToCoverQuantity": 1.7},
    ]
    client = PostClient(lambda *_: Reply(json.dumps(rows).encode()))
    found = s.FinraProvider(client).fetch_observations(
        "SHORT_AAPL", start=dt.date(2024, 3, 1), end=dt.date(2024, 3, 31)
    )
    assert [float(o.value) for o in found] == [1.7]
    assert client.asked[0][1]["compareFilters"][0]["fieldValue"] == "AAPL"


def test_put_call_skips_days_without_a_file():
    def reply(path, _):
        if "2024-03-05" in path:
            return Reply(json.dumps(
                {"ratios": [{"name": "TOTAL PUT/CALL RATIO", "value": "0.9"},
                            {"name": "EQUITY PUT/CALL RATIO", "value": "0.61"}]}).encode())
        return Reply(b"", 403)

    found = s.PutCallProvider(Client(reply)).fetch_observations(
        "PUT_CALL", start=dt.date(2024, 3, 1), end=dt.date(2024, 3, 8)
    )
    assert [(o.event_time.day, o.value) for o in found] == [(5, Decimal("0.61"))]


def test_a_refusal_is_an_error_not_an_empty_series():
    with pytest.raises(ProviderError):
        s.CryptoFearGreedProvider(answer({}, 500)).fetch_observations("CRYPTO_FNG")
    with pytest.raises(UnsupportedError):
        s.FinraProvider(answer([])).series_spec("SHORT_not a ticker")


def test_no_two_sources_claim_one_series():
    codes = ["UST10Y", "COT_GOLD", "SHORT_AAPL", "PUT_CALL", "CRYPTO_FNG", "FUNDING_BTC", "VIX"]
    claims = [sum(p(answer([])).find(c) is not None for p in s.OPEN_SERIES_PROVIDERS) for c in codes]
    assert claims == [1, 1, 1, 1, 1, 1, 0]


def test_stablecoin_supply_is_in_billions_and_leaves_out_today():
    def row(day, dollars):
        at = int(dt.datetime.combine(day, dt.time(), tzinfo=UTC).timestamp())
        return {"date": str(at), "totalCirculatingUSD": {"peggedUSD": dollars, "peggedEUR": 1}}

    today = dt.datetime.now(UTC).date()
    yesterday = today - dt.timedelta(days=1)
    found = s.DefiLlamaProvider(
        answer([row(yesterday, 279_098_048_858.91), row(today, 1.0)])
    ).fetch_observations("STABLECOINS", start=today - dt.timedelta(days=9))
    assert [float(o.value) for o in found] == [279.098]
