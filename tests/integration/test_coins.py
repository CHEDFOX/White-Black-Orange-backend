"""Any coin: found under its ticker, from a source with enough history, and named."""

from __future__ import annotations

import datetime as dt

import pytest

from app.core.errors import NotFoundError, ProviderRateLimitError
from app.db.models.enums import InstrumentType
from app.forecasting.master.markets import Market
from app.providers.base import ProviderInstrument
from app.services import onboarding
from tests.integration.test_predictions import FakeBinance

pytestmark = pytest.mark.database


class Source(FakeBinance):
    """A source that knows ``tickers``, with ``days`` of history, or refuses."""

    def __init__(self, *tickers, days=700, kind="crypto", refuses=None):
        super().__init__()
        self.tickers, self.kind, self.refuses = tickers, kind, refuses
        self.path = self.path[-days:]
        self.origin = self.until - dt.timedelta(days=days - 1)
        self.asked = 0

    def resolve_instrument(self, symbol, *, exchange_hint=None):
        self.asked += 1
        if self.refuses:
            raise self.refuses
        ticker = symbol.removesuffix(".US")
        if ticker not in self.tickers:
            return None
        coin = self.kind == InstrumentType.CRYPTO
        return ProviderInstrument(
            provider_symbol=symbol, symbol=f"{ticker}-USD" if coin else ticker, name=ticker,
            exchange_code="BINANCE", currency="USD", instrument_type=self.kind, timezone="UTC",
        )


@pytest.fixture
def sources(monkeypatch):
    def use(**providers):
        monkeypatch.setattr(onboarding, "active_provider_keys", lambda: list(providers))
        monkeypatch.setattr(onboarding, "get_provider", providers.__getitem__)
        return providers

    return use


def stored_from(db, found):
    return onboarding.feed_for(db, found.instrument).source.key


def test_a_ticker_no_stock_source_has_is_tried_as_a_coin(db, sources):
    used = sources(yahoo_chart=Source(), binance=Source("ZZZ"))
    found = onboarding.ensure_instrument(db, "ZZZ")
    assert found.instrument.symbol == "ZZZ-USD"
    assert "this is the coin" in found.notes[0]
    asked = used["yahoo_chart"].asked
    assert onboarding.ensure_instrument(db, "ZZZ").instrument.id == found.instrument.id
    assert used["yahoo_chart"].asked == asked, "it is known to be a coin by now"


def test_a_share_wins_over_a_coin_with_its_ticker(db, sources):
    sources(yahoo_chart=Source("ZZZ", kind="common_stock"), binance=Source("ZZZ"))
    assert onboarding.ensure_instrument(db, "ZZZ").instrument.symbol == "ZZZ"
    asked_for = onboarding.ensure_instrument(db, "ZZZ", Market.CRYPTO)
    assert (asked_for.instrument.symbol, asked_for.notes) == ("ZZZ-USD", [])


def test_a_busy_stock_source_does_not_turn_a_share_into_a_coin(db, sources):
    sources(yahoo_chart=Source(refuses=ProviderRateLimitError("busy")), binance=Source("ZZZ"))
    with pytest.raises(onboarding.ProviderUnavailableError):
        onboarding.ensure_instrument(db, "ZZZ")


def test_a_famous_ticker_says_which_was_meant(db, sources):
    sources(binance=Source("LTC", "SOLO"))
    assert 'add "market": "stock"' in onboarding.ensure_instrument(db, "LTC").notes[0]
    assert onboarding.ensure_instrument(db, "LTC-USD").notes == []


def test_a_renamed_coin_is_followed(db, sources):
    sources(binance=Source("GRAM", "TON"))
    found = onboarding.ensure_instrument(db, "TON")
    assert (found.instrument.symbol, found.notes) == ("GRAM-USD", ["TON now trades as GRAM."])


def test_the_source_with_enough_history_is_used(db, sources):
    sources(binance=Source("ZZZ", days=90), okx_spot=Source("ZZZ"))
    found = onboarding.ensure_instrument(db, "ZZZ", Market.CRYPTO)
    assert stored_from(db, found) == "okx_spot"


def test_a_young_coin_is_taken_when_nobody_has_more(db, sources):
    sources(binance=Source("ZZZ", days=90), okx_spot=Source())
    found = onboarding.ensure_instrument(db, "ZZZ", Market.CRYPTO)
    assert stored_from(db, found) == "binance" and found.bars_added


def test_a_short_history_is_not_kept_while_a_better_source_is_busy(db, sources):
    used = sources(
        binance=Source("ZZZ", days=90), okx_spot=Source(refuses=ProviderRateLimitError("busy"))
    )
    with pytest.raises(onboarding.ProviderUnavailableError):
        onboarding.ensure_instrument(db, "ZZZ", Market.CRYPTO)
    used["okx_spot"] = Source("ZZZ")
    sources(**used)
    found = onboarding.ensure_instrument(db, "ZZZ", Market.CRYPTO)
    assert stored_from(db, found) == "okx_spot"


def test_what_nobody_has_is_said_to_be_missing(db, sources):
    sources(yahoo_chart=Source(), binance=Source())
    with pytest.raises(NotFoundError, match="yahoo_chart"):
        onboarding.ensure_instrument(db, "ZZZ")
