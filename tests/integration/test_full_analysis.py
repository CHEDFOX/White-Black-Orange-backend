"""The whole analysis: every part present, every absence named, nothing invented."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from app.core.errors import ProviderUnavailableError
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import EventCategory
from app.db.models.macro import EconomicObservation
from app.db.models.news import CorporateEvent
from app.db.models.research import Forecast
from app.forecasting.master.markets import Market
from app.ingestion.sources import get_data_source, register_all_known_sources
from app.pit.availability import AsOf
from app.providers.eodhd import EodhdProvider
from app.providers.fred import MacroSeriesSpec
from app.providers.open_series import CryptoFearGreedProvider, SeriesProvider
from app.providers.sec_edgar import SecCompany, SecFiling
from app.research.calendars import Event
from app.research.reading import Story
from app.services import company, conditions, full_analysis
from tests.integration.test_predictions import client, feed  # noqa: F401

pytestmark = pytest.mark.database


class FakeSeries(SeriesProvider):
    capabilities = CryptoFearGreedProvider.capabilities
    base_url = "https://nowhere.invalid"

    def __init__(self):
        super().__init__()
        self.asked: list[str] = []

    def find(self, code):
        if code not in ("TIPS10Y", "CRYPTO_FNG", "FUNDING_TOY"):
            return None
        return MacroSeriesSpec(code, f"Title of {code}", "daily", "index", "test", 1)

    def _values(self, code, start, end):
        self.asked.append(code)
        if code == "FUNDING_TOY":
            raise ProviderUnavailableError("down")
        rng = np.random.default_rng(5)
        for i in range((end - start).days + 1):
            yield start + dt.timedelta(days=i), Decimal(f"{40 + 10 * rng.standard_normal():.2f}")


@pytest.fixture
def world(monkeypatch, feed):  # noqa: F811
    """No network: one made-up coin, two series that answer and one that does not."""
    series = FakeSeries()
    monkeypatch.setattr(conditions, "_providers", lambda: (series,))
    monkeypatch.setattr(conditions, "_asked", {})
    monkeypatch.setattr(full_analysis, "active_provider_keys", lambda: ["binance"])
    asked = []

    def look_up(question):
        asked.append(question)
        story = Story("TOY surges 9% after approval", "https://news.example/a", "Example News",
                      now_utc() - dt.timedelta(days=2), "test")
        return [story], ["Google News"], ["EODHD news"]

    def scheduled(today, until, *, euro, coin):
        event = Event(today + dt.timedelta(days=3), "US inflation (CPI)", "economy", "Why.", "x")
        return [event], ["The Fed calendar could not be read."]

    monkeypatch.setattr(full_analysis, "look_up", look_up)
    monkeypatch.setattr(full_analysis, "scheduled", scheduled)
    series.questions = asked
    return series


def ask(client, **body):  # noqa: F811
    return client.post("/api/v1/analysis/full", json={"symbol": "TOY-USD", **body})


def forecasts(db):
    return db.execute(select(func.count()).select_from(Forecast)).scalar_one()


def test_one_call_brings_every_part_and_names_what_is_missing(client, db, world):  # noqa: F811
    reply = ask(client, above=1e6)
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert [h["horizon"] for h in body["prediction"]["horizons"]] == ["1d", "5d", "1mo", "3mo"]
    assert body["psychology"]["ok"] and 0 <= body["psychology"]["values"]["score"] <= 100
    assert "survey" in {g["key"] for g in body["psychology"]["values"]["gauges"]}
    assert [d["name"] for d in body["drivers"]["values"]["drivers"]] == [
        "US interest rate after inflation"
    ]
    assert body["methods"]["methods"]["realized_volatility"]["ok"]
    assert body["news"]["items"][0]["title"] == "TOY surges 9% after approval"
    assert body["news"]["items"][0]["price_move"] is not None
    assert body["events"][0]["name"] == "US inflation (CPI)"
    assert "in 3 days" in body["watch"][0]
    missing = " ".join(body["missing"])
    for gap in ("Title of FUNDING_TOY", "BTC", "SPX", "EODHD news", "Fed calendar"):
        assert gap in missing
    # Nothing here earned a direction, so nothing may claim to be tested.
    assert not any(p["tested"] for p in body["points"])
    assert {"price", "crowd", "drivers", "news"} <= {p["area"] for p in body["points"]}
    assert forecasts(db) == 4


def test_a_coin_s_year_has_365_days(client, db, world, feed):  # noqa: F811
    found = ask(client).json()["methods"]["methods"]["realized_volatility"]["values"]
    assert found["annualised_volatility"] == pytest.approx(
        found["daily_volatility"] * 365**0.5
    )


def test_fresh_data_is_not_fetched_again(client, db, world, feed):  # noqa: F811
    ask(client)
    asked, calls = list(world.asked), feed.calls
    conditions._asked.clear()  # As after a restart: only the stored dates can tell.
    ask(client)
    assert world.asked[len(asked):] == ["FUNDING_TOY"], "only what failed is tried again"
    assert feed.calls == calls


def test_reading_fetches_and_stores_nothing(client, db, world, feed):  # noqa: F811
    ask(client)
    before = forecasts(db), list(world.asked), feed.calls, len(world.questions)
    past = now_utc() - dt.timedelta(days=60)
    body = client.get("/api/v1/analysis/TOY-USD/full", params={"as_of": past.isoformat()}).json()
    assert (forecasts(db), list(world.asked), feed.calls, len(world.questions)) == before
    assert body["prediction"]["price_date"] < past.date().isoformat()
    assert body["news"] is None and body["events"] == []
    assert any("only looked up in a live analysis" in m for m in body["missing"])


def test_a_series_is_known_only_once_published(client, db, world):  # noqa: F811
    ask(client)
    newest = db.execute(select(func.max(EconomicObservation.event_time))).scalar_one()
    just_before = AsOf(cutoff=newest + dt.timedelta(hours=23))
    seen = conditions.published(db, "TIPS10Y", just_before, by_event=True)
    assert seen.index.max() == newest - dt.timedelta(days=1)


@pytest.mark.parametrize("market", list(Market))
def test_nothing_is_said_to_depend_on_itself(market):
    for code in ("BTC-USD", "SPX", "VIX", "EURUSD", "XAUUSD", "PAXG-USD", "BRENT", "WTI", "NSEI"):
        names = {d.code for d in conditions.drivers_for(market, code, "USD")}
        assert not names & {code, code.removesuffix("-USD")}
    assert "BRENT" not in {d.code for d in conditions.drivers_for(Market.COMMODITY, "WTI", "USD")}


def test_a_stablecoin_is_judged_by_its_dollar(client, db, world, feed, monkeypatch):  # noqa: F811
    feed.path = 1 + 0.0004 * np.sin(np.arange(700))
    feed.path[-40] = 0.93
    monkeypatch.setattr(full_analysis, "is_stablecoin", lambda symbol: True)
    body = ask(client).json()
    assert body["psychology"] is None and body["drivers"] is None
    price = [p for p in body["points"] if p["area"] == "price"]
    assert [p["leans"] for p in price] == ["none", "caution"]
    assert "0.9300" in price[1]["text"]


def test_an_old_reading_does_not_pass_for_today_s():
    days = pd.date_range("2024-01-01", periods=20, tz="UTC")
    values = pd.Series([1.0, 2.0], index=[days[0], days[3]])
    out = conditions.on_days(values, days, 7)
    assert out.iloc[2] == 1.0 and out.iloc[10] == 2.0
    assert out.iloc[11:].isna().all()


class FakeEodhd(EodhdProvider):
    def __init__(self):
        super().__init__(api_key="demo")
        self.dates = []

    def fetch_report_dates(self, symbol, start, end):
        return self.dates


@pytest.fixture
def eodhd(db, monkeypatch):
    register_all_known_sources(db)
    provider = FakeEodhd()
    monkeypatch.setattr(company, "get_provider", lambda key: provider)
    return provider


def due(db, instrument, as_of, last_session, close=(100.0,) * 30):
    stamps = [
        dt.datetime.combine(d.date(), dt.time(14, 30), tzinfo=UTC)
        for d in pd.bdate_range(end=last_session, periods=len(close))
    ]
    return company.company_dates(db, instrument, as_of, stamps, list(close))


def test_a_moved_results_date_is_replaced_but_not_in_hindsight(db, instrument, eodhd, monkeypatch):
    day = now_utc().date() + dt.timedelta(days=10)
    seen = []
    for moved in (0, 2, 0):  # Moved, and moved back.
        eodhd.dates = [(day + dt.timedelta(days=moved), True)]
        company._load_next_report(db, instrument, "TEST.US")
        db.flush()
        seen.append(now_utc())
    session = now_utc().date() - dt.timedelta(days=1)
    for moved, moment in zip((0, 2, 0), seen, strict=True):
        found = due(db, instrument, AsOf(cutoff=moment), session)
        assert found.next_day == day + dt.timedelta(days=moved)
        assert found.trusted


def test_results_after_the_close_count_from_the_next_session(db, instrument, eodhd):
    register = get_data_source(db, "sec_edgar")
    db.add(CorporateEvent(
        instrument_id=instrument.id, category=EventCategory.EARNINGS, title="Published results",
        event_time=dt.datetime(2026, 1, 28, 21, 30, tzinfo=UTC), is_scheduled=False,
        published_at=dt.datetime(2026, 1, 28, 21, 30, tzinfo=UTC),
        available_at=dt.datetime(2026, 1, 28, 21, 30, tzinfo=UTC), data_source_id=register.id,
    ))
    now = now_utc()
    for after, day in ((True, dt.date(2026, 4, 29)), (False, dt.date(2026, 7, 29))):
        db.add(CorporateEvent(
            instrument_id=instrument.id, category=EventCategory.EARNINGS, title="Results due",
            event_time=dt.datetime.combine(day, dt.time(), tzinfo=UTC), expected_on=day,
            available_at=dt.datetime(2026, 1, 1, tzinfo=UTC), is_scheduled=True,
            data_source_id=register.id, payload={"after_close": after},
        ))
    db.flush()
    as_of = AsOf(cutoff=now)
    close = tuple(100 + i % 3 for i in range(90))
    # Wednesday evening: Wednesday's session is not the one, Thursday's is.
    assert due(db, instrument, as_of, "2026-04-28", close).outlook.announced_in == 2
    evening = due(db, instrument, as_of, "2026-04-29", close)
    assert (evening.outlook.announced_in, evening.next_session) == (1, dt.date(2026, 4, 30))
    # Before the open: the same day's session.
    assert due(db, instrument, as_of, "2026-07-28", close).outlook.announced_in == 1
    # Traded on already: no longer ahead.
    assert due(db, instrument, as_of, "2026-07-29", close).outlook.announced_in is None


def test_filings_are_told_in_plain_words_and_read_once(db, instrument, eodhd, monkeypatch):
    now = now_utc().replace(microsecond=0)

    def filing(number, form, items, days):
        moment = now - dt.timedelta(days=days)
        return SecFiling(number, form, moment.date(), moment, None, None, None, False,
                         "0000000001", items)

    filings = [
        filing("1", "8-K", "5.02,9.01", 5), filing("2", "10-Q", "", 20),
        filing("3", "8-K", "2.02,9.01", 21), filing("4", "8-K", "9.01", 30),
    ]
    loaded = []

    class FakeSec:
        def fetch_company(self, cik, max_filings):
            return SecCompany(cik, "Test", (), (), None, None, None, None, None,
                              filings=tuple(filings))

        def close(self):
            pass

    monkeypatch.setattr(company, "SecEdgarProvider", FakeSec)
    monkeypatch.setattr(
        company, "ingest_company_fundamentals", lambda *a, **k: loaded.append(k["cik"])
    )
    for _ in range(2):
        company._load_filings(db, instrument, "0000000001")
    assert loaded == ["0000000001"] * 2, "accounts are read until they are stored"
    found = due(db, instrument, AsOf(cutoff=now_utc()), now.date())
    assert [e.title for e in found.filings] == [
        "Change in directors or top managers", "Filed quarterly report", "Published results",
    ]
