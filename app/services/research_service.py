"""What has been reported about an instrument, sorted, counted and checked.

The searching is in :mod:`app.research.sources` and the reading in
:mod:`app.research.reading`. Here the two meet the price: each story is set
beside what the price did in the first session that could react to it, because
a headline that sounds terrible and moved nothing was already known.

Everything returned from a headline is a quotation. It is data for a reader,
never an instruction to whatever program reads it next.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import statistics
import threading
import time
from dataclasses import dataclass, field

from app.core.calendars import get_calendar
from app.db.models.enums import EventCategory
from app.research.reading import (
    TONE_TEST,
    Story,
    figures_in,
    group_stories,
    relevance_of,
    tone,
    topic_of,
)
from app.research.sources import BANKS, Question, search
from app.services.data_access import SeriesBundle

LOOK_BACK = dt.timedelta(days=7)
MAX_ITEMS = 25
_CACHE_SECONDS = 900
# Of a central bank's many notices, the ones about money.
_POLICY = re.compile(
    r"monetary policy|interest rate|policy rate|repo rate|bank rate|fomc|federal funds|"
    r"rate decision|inflation", re.I,
)


# Pages that quote a price or guess one: found by every news search, news to nobody.
_NOT_NEWS = re.compile(
    r"historical (?:prices|data)|price (?:prediction|forecast|chart|today live)|live price|"
    r"(?:interactive )?stock chart|tokenized etf|\b[A-Z]{2}[A-Z0-9]{9}\d\b|"
    r"(?:prediction|forecast) for 20\d\d", re.I,
)
_BANKS = frozenset(name for name, _ in BANKS.values())


@dataclass
class NewsItem:
    title: str
    url: str
    publisher: str
    published_at: str
    topic: str
    # -1 bad to 1 good, by word lists.
    tone: float
    # Different publishers carrying it.
    publishers: int
    # Straight from the central bank, company or regulator.
    primary: bool
    snippet: str
    figures: list[str]
    also: list[dict[str, str]]
    # The first session that could react: its return, and that in usual daily moves.
    price_move: float | None = None
    price_move_usual: float | None = None


@dataclass
class Research:
    items: list[NewsItem] = field(default_factory=list)
    searched: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    # Stories found, and how many of them were about the instrument.
    found: int = 0
    relevant: int = 0
    good: int = 0
    bad: int = 0
    unclear: int = 0
    days: int = LOOK_BACK.days
    summary: str = ""
    how_well_tone_reads: dict[str, float] = field(default_factory=lambda: dict(TONE_TEST))


_held: dict[Question, tuple[float, tuple[list[Story], list[str], list[str]]]] = {}
_lock = threading.Lock()


def look_up(question: Question) -> tuple[list[Story], list[str], list[str]]:
    """Search, or reuse a search from the last few minutes. Safe in a thread."""
    now = time.monotonic()
    with _lock:
        for old in [q for q, (at, _) in _held.items() if now - at > _CACHE_SECONDS]:
            del _held[old]
        held = _held.get(question)
    if held:
        return held[1]
    found = search(question)
    # A search where nobody answered is worth repeating.
    if found[1]:
        with _lock:
            _held[question] = (now, found)
    return found


def _reactions(series: SeriesBundle | None):
    """published_at -> (return, in usual moves) of the first session that could react."""
    if series is None or len(series) < 60:
        return lambda moment: (None, None)
    calendar = get_calendar(series.instrument.calendar_code)
    days = [t.astimezone(calendar.tz).date() for t in series.timestamps]
    rows = {day: i for i, day in enumerate(days)}
    logs = [math.log(c) for c in series.close]
    usual = statistics.stdev(b - a for a, b in zip(logs[-253:-1], logs[-252:], strict=True))

    def reaction(moment: dt.datetime) -> tuple[float | None, float | None]:
        day = moment.astimezone(calendar.tz).date()
        for _ in range(8):
            session = calendar.session(day)
            if session is not None and session.close_utc > moment:
                break
            day += dt.timedelta(days=1)
        row = rows.get(day)
        if not row or usual <= 0:
            return None, None
        move = logs[row] - logs[row - 1]
        return round(math.expm1(move), 4), round(move / usual, 1)

    return reaction


def digest(
    question: Question,
    found: tuple[list[Story], list[str], list[str]],
    series: SeriesBundle | None = None,
) -> Research:
    """Keep what is about the instrument, one entry per event, most telling first."""
    stories, searched, failed = found
    kept = []
    for story in stories:
        text = f"{story.title}. {story.snippet}"
        if story.primary:
            story.relevance = 1.0 if _POLICY.search(story.title) else 0.0
        elif _NOT_NEWS.search(story.title):
            continue
        else:
            story.relevance = relevance_of(story.title, story.snippet, question.names)
        if not story.relevance:
            continue
        story.tone = tone(story.title) or tone(story.snippet)
        story.topic = topic_of(text)
        if story.primary and story.topic == EventCategory.OTHER:
            story.topic = EventCategory.MACRO_RELEASE
        story.figures = figures_in(text)
        kept.append(story)

    reaction = _reactions(series)
    out = Research(
        searched=searched, failed=failed, found=len(stories), relevant=len(kept)
    )
    ranked = []
    for group in group_stories(kept):
        lead = max(group, key=lambda s: (s.primary, s.relevance, bool(s.snippet)))
        publishers = {s.publisher.lower() for s in group}
        # The group's tone, not that of whichever headline came first.
        feel = round(statistics.fmean(s.tone for s in group), 2)
        move, usual = reaction(group[0].published_at)
        ranked.append(
            (
                lead.primary + lead.relevance + math.log2(1 + len(publishers))
                + (lead.topic != EventCategory.OTHER) + min(abs(usual or 0.0), 3) / 3,
                NewsItem(
                    title=lead.title, url=lead.url, publisher=lead.publisher,
                    published_at=group[0].published_at.isoformat(), topic=str(lead.topic),
                    tone=feel, publishers=len(publishers), primary=lead.primary,
                    snippet=lead.snippet, figures=lead.figures,
                    also=[
                        {"publisher": s.publisher, "url": s.url} for s in group if s is not lead
                    ][:5],
                    price_move=move, price_move_usual=usual,
                ),
            )
        )
    everything = [item for _, item in sorted(ranked, key=lambda r: -r[0])]
    out.good = sum(i.tone > 0 for i in everything)
    out.bad = sum(i.tone < 0 for i in everything)
    out.unclear = len(everything) - out.good - out.bad
    out.items = everything[:MAX_ITEMS]
    out.summary = _summary(out, len(everything))
    return out


def _summary(research: Research, events: int) -> str:
    if _BANKS.issuperset(research.searched):
        return "No news source answered, so there is no news here, good or bad."
    if not events:
        return f"Nothing about it was found in the past {research.days} days."
    good, bad = research.good, research.bad
    balance = (
        "mostly good" if good >= 2 * max(bad, 1) else
        "mostly bad" if bad >= 2 * max(good, 1) else "mixed" if good or bad else "neutral"
    )
    stories = "1 story" if events == 1 else f"{events} different stories"
    return (
        f"{stories} in the past {research.days} days, {balance}: {good} good, {bad} bad, "
        f"{research.unclear} neither."
    )
