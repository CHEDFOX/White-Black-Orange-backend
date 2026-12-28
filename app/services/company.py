"""What a company has filed, and when it next reports.

Past results come from SEC filings, stamped to the second they were accepted.
The next date comes from EODHD's calendar. Both are stored as events, so a
forecast made last month can be repeated with what was known last month.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.calendars import get_calendar
from app.core.config import settings
from app.core.errors import PlatformError
from app.core.logging import get_logger
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import EventCategory
from app.db.models.fundamentals import Filing
from app.db.models.instrument import Instrument
from app.db.models.news import CorporateEvent
from app.forecasting.master.reports import Filing as ReportFiling
from app.forecasting.master.reports import (
    ReportHistory,
    ReportOutlook,
    reaction_rows,
    report_times,
)
from app.ingestion.fundamentals import ingest_company_fundamentals
from app.ingestion.sources import get_data_source, register_all_known_sources
from app.pit.availability import AsOf
from app.pit.queries import events_as_of
from app.providers.eodhd import EodhdProvider
from app.providers.registry import active_provider_keys, get_provider
from app.providers.sec_edgar import SecEdgarProvider, SecFiling
from app.services.conditions import may_ask

log = get_logger(__name__)

# How far ahead a calendar date is taken as the company's own announcement
# rather than the calendar's guess.
TRUSTED_AHEAD = dt.timedelta(days=21)
_RECENT = dt.timedelta(days=120)

# 8-K item -> what it means to a reader. Only the ones that move prices.
_ITEMS = {
    "1.01": "signed a major agreement", "1.02": "ended a major agreement",
    "1.03": "bankruptcy", "1.05": "cybersecurity incident",
    "2.01": "completed an acquisition or sale", "2.02": "published results",
    "2.03": "took on major debt", "2.05": "restructuring costs", "2.06": "wrote down assets",
    "3.01": "listing at risk", "4.01": "changed auditor",
    "4.02": "earlier accounts can no longer be relied on",
    "5.01": "change of control", "5.02": "change in directors or top managers",
    "7.01": "statement to investors", "8.01": "other important news",
}
# Reports with accounts in them, newest first in the SEC's list.
_ACCOUNTS = ("10-Q", "10-K", "20-F", "40-F")
_FORMS = {"10-Q": "quarterly report", "10-K": "annual report", "SC 13D": "a large holder's stake"}


def filing_title(filing: SecFiling) -> str | None:
    """A filing in plain words; None when it is routine."""
    if filing.form == "8-K":
        said = [_ITEMS[i.strip()] for i in filing.items.split(",") if i.strip() in _ITEMS]
        return "; ".join(said).capitalize() if said else None
    name = _FORMS.get(filing.form.removesuffix("/A"))
    return f"Filed {name}" if name else None


def _add(session: Session, event: CorporateEvent) -> None:
    """Store an event once, on top of the bare "8-K filed" the accounts loader leaves."""
    titles = session.execute(
        select(CorporateEvent.title).where(
            CorporateEvent.instrument_id == event.instrument_id,
            CorporateEvent.category == event.category,
            CorporateEvent.event_time == event.event_time,
            CorporateEvent.data_source_id == event.data_source_id,
        )
    ).scalars().all()
    if event.title not in titles:
        event.revision = len(titles)
        session.add(event)
        session.flush()


def _load_filings(session: Session, instrument: Instrument, cik: str) -> None:
    source = get_data_source(session, "sec_edgar")
    assert source is not None
    provider = SecEdgarProvider()
    try:
        company = provider.fetch_company(cik, max_filings=2000)
        accounts = next((f for f in company.filings if f.form in _ACCOUNTS), None)
        read = accounts is None or session.execute(
            select(Filing.id).where(Filing.accession_number == accounts.accession)
        ).first()
        if not read:
            ingest_company_fundamentals(
                session, provider=provider, data_source=source, instrument=instrument, cik=cik
            )
    finally:
        provider.close()
    dated = [f for f in company.filings if f.accepted_at is not None]
    results = set(
        report_times([ReportFiling(f.form, f.items, f.accepted_at) for f in dated])  # type: ignore[arg-type]
    )
    recent = now_utc() - _RECENT
    for filing in dated:
        accepted = filing.accepted_at
        assert accepted is not None
        if accepted in results and filing.form == "8-K":
            category, title = EventCategory.EARNINGS, "Published results"
        elif accepted >= recent and (words := filing_title(filing)):
            category, title = EventCategory.FILING, words
        else:
            continue
        _add(session, CorporateEvent(
            instrument_id=instrument.id, issuer_id=instrument.issuer_id, category=category,
            title=title, event_time=accepted, published_at=accepted, available_at=accepted,
            source_url=filing.url, data_source_id=source.id, is_scheduled=False,
            importance=80 if category == EventCategory.EARNINGS else 50,
            payload={"form": filing.form, "items": filing.items},
        ))


def _load_next_report(session: Session, instrument: Instrument, symbol: str) -> None:
    provider = get_provider("eodhd")
    assert isinstance(provider, EodhdProvider)
    now = now_utc()
    coming = provider.fetch_report_dates(
        symbol, now.date(), now.date() + dt.timedelta(days=120)
    )
    source = get_data_source(session, "eodhd")
    assert source is not None
    held = session.execute(
        select(CorporateEvent).where(
            CorporateEvent.instrument_id == instrument.id,
            CorporateEvent.category == EventCategory.EARNINGS,
            CorporateEvent.is_scheduled.is_(True),
            CorporateEvent.expected_on >= now.date(),
        )
    ).scalars().all()
    # A changed date replaces the old one from now on, not in hindsight.
    current = {
        (e.expected_on, e.payload.get("after_close")): e for e in held if e.superseded_at is None
    }
    for key, old in current.items():
        if key not in coming:
            old.superseded_at = now
    session.flush()
    for day, after in coming:
        if (day, after) in current:
            continue
        session.add(CorporateEvent(
            instrument_id=instrument.id, issuer_id=instrument.issuer_id,
            category=EventCategory.EARNINGS, title="Results due",
            event_time=dt.datetime.combine(day, dt.time(), tzinfo=UTC),
            published_at=None, available_at=now, expected_on=day, is_scheduled=True,
            is_confirmed=False, data_source_id=source.id, importance=80,
            revision=sum(e.expected_on == day for e in held),
            payload={"after_close": after},
        ))
    session.flush()


def refresh_company(session: Session, instrument: Instrument, eodhd_symbol: str = "") -> list[str]:
    """Bring filings and the next report date up to date; notes on what failed."""
    notes: list[str] = []
    cik = instrument.issuer.cik if instrument.issuer else None
    if get_data_source(session, "sec_edgar") is None:
        register_all_known_sources(session)
    for name, wanted, load in (
        ("company filings (SEC)", bool(cik) and settings.sec_enabled,
         lambda: _load_filings(session, instrument, str(cik))),
        ("next results date", bool(eodhd_symbol) and "eodhd" in active_provider_keys(),
         lambda: _load_next_report(session, instrument, eodhd_symbol)),
    ):
        if not wanted or not may_ask(f"{name}:{instrument.id}"):
            continue
        try:
            with session.begin_nested():
                load()
        except PlatformError as exc:
            log.warning("company_refresh_failed", what=name, error=exc.message)
            notes.append(f"The {name} could not be fetched just now.")
    if not cik:
        notes.append(
            "Company accounts and filings: only read for companies that report to the US SEC, "
            "and no SEC number is known for this one."
        )
    session.commit()
    return notes


@dataclass
class CompanyDates:
    """Past and coming results, as known at one moment."""

    outlook: ReportOutlook | None = None
    next_day: dt.date | None = None
    # The first session that can react to it.
    next_session: dt.date | None = None
    trusted: bool = False
    filings: list[CorporateEvent] = field(default_factory=list)


def company_dates(
    session: Session, instrument: Instrument, as_of: AsOf,
    timestamps: list[dt.datetime], close: list[float],
) -> CompanyDates:
    """Read what is stored: how past results moved the price, and when the next are due."""
    events = events_as_of(
        session, instrument.id, as_of, categories=(EventCategory.EARNINGS, EventCategory.FILING)
    ).rows
    out = CompanyDates(
        filings=[
            e for e in events
            if not e.is_scheduled and not e.title.endswith(" filed")
            and e.event_time >= as_of.cutoff - _RECENT
        ]
    )
    past = [e.event_time for e in events if e.category == EventCategory.EARNINGS
            and not e.is_scheduled]
    calendar = get_calendar(instrument.calendar_code)
    days = [t.astimezone(calendar.tz).date() for t in timestamps]
    rows = reaction_rows(days, past)
    history = ReportHistory(close, rows)

    coming = session.execute(
        select(CorporateEvent).where(
            CorporateEvent.instrument_id == instrument.id,
            CorporateEvent.category == EventCategory.EARNINGS,
            CorporateEvent.is_scheduled.is_(True),
            CorporateEvent.expected_on >= days[-1],
            CorporateEvent.available_at <= as_of.cutoff,
            (CorporateEvent.superseded_at.is_(None))
            | (CorporateEvent.superseded_at > as_of.cutoff),
        ).order_by(CorporateEvent.expected_on)
    ).scalars().all()
    announced_in = None
    for event in coming:
        day = event.expected_on
        assert day is not None
        after = event.payload.get("after_close")
        if after is None:
            # Not said: whatever this company usually does.
            late = [p.astimezone(calendar.tz).time() >= calendar.close_time for p in past[-8:]]
            after = not late or sum(late) * 2 >= len(late)
        first = day + dt.timedelta(days=int(after))
        while not calendar.is_trading_day(first):
            first += dt.timedelta(days=1)
        if first <= days[-1]:
            continue  # Already in the price.
        ahead = calendar.trading_days_between(days[-1] + dt.timedelta(days=1), first)
        out.next_day, out.next_session, announced_in = day, first, len(ahead)
        out.trusted = day - as_of.cutoff.date() <= TRUSTED_AHEAD
        break
    # Without past reports there is no telling how much this one matters.
    if len(rows):
        out.outlook = ReportOutlook(history, announced_in)
    return out
