"""Finding and reading news: quoted exactly, counted once, and never obeyed."""

from __future__ import annotations

import datetime as dt
import logging

import httpx
import pytest

from app.core.coins import same_coin
from app.core.timeutil import UTC
from app.db.models.enums import EventCategory
from app.db.models.instrument import Instrument
from app.forecasting.master.markets import Market
from app.pit.availability import AsOf
from app.research import calendars, sources
from app.research.reading import Story, clean, figures_in, group_stories, tone, topic_of
from app.research.sources import parse_feed, question_for, short_name
from app.services.data_access import SeriesBundle
from app.services.research_service import digest

NOW = dt.datetime(2026, 12, 14, 15, 0, tzinfo=UTC)  # A Monday, New York is open.
WEEK_AGO = NOW - dt.timedelta(days=7)


def story(title, publisher="Reuters", hours=0, **extra):
    return Story(title, f"https://example.com/{abs(hash((title, publisher)))}", publisher,
                 NOW + dt.timedelta(hours=hours), "test", **extra)


@pytest.mark.parametrize(
    ("headline", "sign"),
    [
        ("Acme beats estimates and raises guidance", 1),
        ("Acme shares plunge after profit warning", -1),
        ("Acme cuts costs", 1),
        ("Acme cuts dividend", -1),
        ("Inflation falls to 2%", 1),
        ("Acme fails to beat estimates", -1),
        ("Acme stock up 4.2%", 1),
        ("Acme down 3% at the open", -1),
        ("Acme to hold annual meeting on Tuesday", 0),
    ],
)
def test_tone(headline, sign):
    assert (tone(headline) > 0) - (tone(headline) < 0) == sign


def test_topics_and_figures_are_the_headline_s_own():
    text = "Acme quarterly revenue rises 12% to $4.5 billion"
    assert topic_of(text) == EventCategory.EARNINGS
    assert figures_in(text) == ["12%", "$4.5 billion"]
    assert all(f in text for f in figures_in(text))


def test_markup_and_invisible_characters_are_removed():
    assert clean("<b>Acme</b> &amp; Co\u202e \n rises&lt;script&gt;x&lt;/script&gt;") == (
        "Acme & Co rises x"
    )


class TestQuestions:
    def test_a_company_is_searched_by_the_name_people_use(self):
        assert short_name("Apple Inc.") == "Apple"
        assert short_name("Reliance Industries Limited") == "Reliance Industries"
        asked = question_for(Market.STOCK, "AAPL", "Apple Inc.", WEEK_AGO)
        assert asked.names == ("Apple", "AAPL")

    def test_a_two_letter_ticker_is_not_a_search_word(self):
        assert question_for(Market.STOCK, "GE", "GE Aerospace", WEEK_AGO).names == ("GE Aerospace",)

    def test_a_pair_brings_both_central_banks(self):
        asked = question_for(Market.FOREX, "EURUSD", "", WEEK_AGO)
        assert asked.central_banks == ("ecb", "fed")
        assert "euro" in asked.names and "dollar" not in asked.names

    def test_an_indian_share_is_searched_in_india(self):
        asked = question_for(Market.STOCK, "TCS", "Tata Consultancy", WEEK_AGO, country="IN")
        assert asked.country == "IN"


FEED = b"""<?xml version="1.0"?><rss><channel>
<item><title>Acme rises 3% - Reuters</title><link>https://news.example/1</link>
 <pubDate>Mon, 14 Dec 2026 12:00:00 GMT</pubDate><source url="x">Reuters</source></item>
<item><title>No date</title><link>https://news.example/2</link></item>
<item><title>Odd link</title><link>javascript:alert(1)</link>
 <pubDate>Mon, 14 Dec 2026 12:00:00 GMT</pubDate></item>
</channel></rss>"""


class TestFeeds:
    def test_only_dated_items_with_web_links_are_kept(self):
        found = parse_feed(FEED, publisher="Google News", found_by="google_news")
        assert [(s.title, s.publisher) for s in found] == [("Acme rises 3%", "Reuters")]
        assert found[0].published_at == dt.datetime(2026, 12, 14, 12, tzinfo=UTC)

    def test_a_feed_that_defines_entities_is_refused(self):
        bomb = b'<!DOCTYPE x [<!ENTITY a "aaaa">]><rss><item><title>&a;</title></item></rss>'
        with pytest.raises(ValueError, match="refused"):
            parse_feed(bomb, publisher="x", found_by="x")


def test_a_source_that_fails_is_named_and_its_key_is_not_logged(monkeypatch, caplog, capsys):
    def broken(_):
        raise httpx.ConnectError("https://api.example/?api_token=SECRET")

    monkeypatch.setattr(
        sources, "sources_for", lambda q: {"Good": lambda q: [story("Acme rises")], "Bad": broken}
    )
    asked = question_for(Market.STOCK, "ACME", "Acme", WEEK_AGO)
    with caplog.at_level(logging.DEBUG):
        stories, answered, failed = sources.search(asked)
    assert (len(stories), answered, failed) == (1, ["Good"], ["Bad"])
    assert "SECRET" not in caplog.text + capsys.readouterr().out


def bundle(closes):
    """Sessions ending on the Monday of ``NOW``, one per weekday."""
    instrument = Instrument(symbol="ACME", exchange_code="XNYS", name="Acme", currency="USD",
                            calendar_code="XNYS", instrument_type="equity")
    days, day = [], NOW.date()
    while len(days) < len(closes):
        if calendars.get_calendar("XNYS").is_trading_day(day):
            days.append(day)
        day -= dt.timedelta(days=1)
    stamps = [dt.datetime(d.year, d.month, d.day, 14, 30, tzinfo=UTC) for d in reversed(days)]
    empty = [None] * len(closes)
    return SeriesBundle(instrument, "1d", "raw", stamps, closes, closes, closes, closes, empty,
                        "USD", AsOf.now())


class TestDigest:
    asked = question_for(Market.STOCK, "ACME", "Acme Inc.", WEEK_AGO)

    def read(self, stories, series=None, searched=("Google News",), failed=()):
        return digest(self.asked, (stories, list(searched), list(failed)), series)

    def test_one_event_told_by_many_counts_once(self):
        out = self.read([
            story("Acme recalls 2 million cars over brakes", "Reuters"),
            story("Acme recalls 2 million cars over faulty brakes", "BBC", hours=2),
            story("Brakes: Acme recalls 2 million cars", "Reuters", hours=3),
            story("Acme opens a new office in Lisbon", "AP"),
        ])
        assert [i.publishers for i in out.items] == [2, 1]
        assert (out.good + out.bad + out.unclear, out.relevant) == (2, 4)

    def test_other_companies_and_quote_pages_are_dropped(self):
        out = self.read([
            story("Zenith wins contract"),
            story("ACME stock price prediction 2030"),
            story("Acme bond US0378331005"),
        ])
        assert (out.found, out.relevant) == (3, 0)
        assert "Nothing about it" in out.summary

    def test_no_answer_is_not_called_no_news(self):
        for searched in ((), ("Federal Reserve",)):
            assert "No news source answered" in self.read([], searched=searched).summary

    def test_a_story_is_set_beside_the_session_that_could_react(self):
        closes = [100.0 * (1.001 if i % 2 else 1.0) for i in range(299)] + [110.0]
        series = bundle(closes)
        friday_night = -62  # After Friday's close: Monday is the first to react.
        out = self.read([story("Acme agrees merger", hours=friday_night)], series)
        assert out.items[0].price_move == pytest.approx(110 / closes[-2] - 1, abs=1e-4)
        assert out.items[0].price_move_usual > 10
        before = self.read([story("Acme agrees merger", hours=-75)], series)
        assert abs(before.items[0].price_move) < 0.002
        after = self.read([story("Acme agrees merger", hours=8)], series)
        assert after.items[0].price_move is None, "no session has reacted yet"


def test_stories_days_apart_are_different_events():
    groups = group_stories([
        story("Acme beats quarterly profit estimates", hours=0),
        story("Acme beats quarterly profit estimates", hours=24 * 5),
    ])
    assert len(groups) == 2


class TestCalendars:
    def test_the_decision_is_on_the_last_day_of_a_meeting(self):
        page = """<h4><a id="1">2026 FOMC Meetings</a></h4>
        <div class="fomc-meeting__month col"><strong>January</strong></div>
        <div class="fomc-meeting__date col">27-28</div>
        <div class="fomc-meeting__month col"><strong>Apr/May</strong></div>
        <div class="fomc-meeting__date col">30-1*</div>
        <div class="fomc-meeting__month col"><strong>June</strong></div>
        <div class="fomc-meeting__date col">3 (unscheduled)</div>"""
        assert calendars.fed_meetings(page) == [dt.date(2026, 1, 28), dt.date(2026, 5, 1)]

    def test_ecb_and_new_york_fed_pages(self):
        ecb = "<dt>04/02/2027</dt><dd>Governing Council of the ECB: monetary policy meeting " \
              "in Frankfurt (Day 2), followed by press conference</dd>"
        assert calendars.ecb_meetings(ecb) == [dt.date(2027, 2, 4)]
        page = '<div>10\n<br/><br/><span><a href="x">Consumer Price Index</a></span></div>'
        found = calendars.ny_fed_days(page, 2026, 12)
        assert [(e.day, e.name) for e in found] == [(dt.date(2026, 12, 10), "US inflation (CPI)")]

    def test_expiry_moves_forward_on_good_friday(self):
        days = [e.day for e in
                calendars.option_expiries(dt.date(2025, 4, 1), dt.date(2025, 5, 31))]
        assert days == [dt.date(2025, 4, 17), dt.date(2025, 5, 16)]

    def test_a_page_that_fails_costs_only_its_own_dates(self, monkeypatch):
        def down(*_):
            raise httpx.ConnectError("no")

        monkeypatch.setattr(calendars, "_held", {})
        monkeypatch.setattr(calendars, "_get", down)
        events, missing = calendars.scheduled(
            dt.date(2026, 3, 2), dt.date(2026, 3, 31), euro=True
        )
        assert [e.kind for e in events] == ["expiry"]
        assert len(missing) == 4

    def test_coins_have_their_own_expiry_day(self):
        found = calendars.coin_expiries(dt.date(2026, 12, 26), dt.date(2027, 3, 31))
        assert [e.day for e in found] == [
            dt.date(2027, 1, 29), dt.date(2027, 2, 26), dt.date(2027, 3, 26)
        ], "December's was on the 25th"
        assert found[-1].name.endswith("(quarterly)")


@pytest.mark.parametrize(
    ("ticker", "name", "same"),
    [
        ("SOL", "Solana", True), ("SOL", "Solar Farm", False), ("PEPE", "Pepe", True),
        ("GRAM", "Gram (prev. Toncoin)", True), ("NEAR", "Venus Protocol", False),
        ("NEVERHEARD", "Whatever", True),
    ],
)
def test_a_namesake_is_not_the_coin(ticker, name, same):
    assert same_coin(ticker, name) is same


@pytest.mark.parametrize(
    ("symbol", "name", "names", "search"),
    [
        ("SOL-USD", "SOL in US dollars", ("Solana", "SOL"), "Solana"),
        # Tickers that are also words are searched as crypto.
        ("OP-USD", "OP in US dollars", ("Optimism", "OP"), "Optimism crypto"),
        ("ZZZ-USD", "ZZZ in US dollars", ("ZZZ",), "ZZZ crypto"),
        ("TOY-USD", "Toy Coin One", ("Toy Coin One", "TOY"), "Toy Coin One"),
    ],
)
def test_a_coin_is_searched_by_the_name_headlines_use(symbol, name, names, search):
    asked = question_for(Market.CRYPTO, symbol, name, dt.datetime(2026, 1, 1, tzinfo=UTC))
    assert asked.names == names and asked.searches[0] == search
