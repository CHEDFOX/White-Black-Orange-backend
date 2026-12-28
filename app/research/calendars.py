"""Dates everybody knows in advance: rate decisions, data releases, expiries.

Taken from the pages of the institutions that set them. A page that cannot be
read costs its own dates and nothing else, and the caller is told which.
"""

from __future__ import annotations

import datetime as dt
import html
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import httpx

from app.core.calendars import get_calendar
from app.core.logging import get_logger

log = get_logger(__name__)

_NEW_YORK = ZoneInfo("America/New_York")
_CACHE = dt.timedelta(hours=12).total_seconds()
_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december",
)


@dataclass(frozen=True, slots=True)
class Event:
    day: dt.date
    name: str
    kind: str  # earnings | rates | economy | expiry
    why: str
    source: str
    # False when the day is our estimate rather than an announcement.
    announced: bool = True


def _get(url: str) -> str:
    reply = httpx.get(
        url, timeout=12, follow_redirects=True,
        headers={"User-Agent": "StockIntelligencePlatform/0.1"},
    )
    reply.raise_for_status()
    return reply.text


def _month(name: str) -> int | None:
    found = [i for i, m in enumerate(_MONTHS, 1) if m.startswith(name.strip().lower()[:3])]
    return found[0] if found else None


def fed_meetings(page: str) -> list[dt.date]:
    """Decision days: the last day of each scheduled meeting."""
    out = []
    parts = re.split(r"(20\d\d) FOMC Meetings", page)
    for year, body in zip(parts[1::2], parts[2::2], strict=False):
        for month, days in re.findall(
            r"fomc-meeting__month[^>]*>\s*<strong>([A-Za-z/]+)</strong>"
            r".*?fomc-meeting__date[^>]*>([^<]+)<",
            body, re.S,
        ):
            numbers = re.findall(r"\d+", days)
            which = _month(month.split("/")[-1])
            if numbers and which and not re.search("unscheduled|notation|cancel", days):
                out.append(dt.date(int(year), which, int(numbers[-1])))
    return sorted(out)


def _fed() -> list[Event]:
    page = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    return [
        Event(day, "US interest rate decision", "rates",
              "The Federal Reserve sets the price of money that every market is priced against.",
              "federalreserve.gov")
        for day in fed_meetings(page)
    ]


def ecb_meetings(page: str) -> list[dt.date]:
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))
    return sorted({
        dt.date(int(y), int(m), int(d))
        for d, m, y in re.findall(
            r"(\d\d)/(\d\d)/(20\d\d) Governing Council of the ECB: "
            r"monetary policy meeting[^/]*?\(Day 2\)", text,
        )
    })


def _ecb() -> list[Event]:
    page = _get("https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html")
    return [
        Event(day, "Euro area interest rate decision", "rates",
              "The European Central Bank sets euro interest rates.", "ecb.europa.eu")
        for day in ecb_meetings(page)
    ]


_RELEASES = {
    "Gross Domestic Product": ("US economic growth", "How fast the US economy is growing."),
    "Personal Income and Outlays": (
        "US spending and PCE inflation", "The inflation figure the Federal Reserve aims at.",
    ),
}


def _bea() -> list[Event]:
    import json

    payload = json.loads(_get("https://apps.bea.gov/API/signup/release_dates.json"))
    out = []
    for name, (title, why) in _RELEASES.items():
        for moment in payload.get(name, {}).get("release_dates", ()):
            day = dt.datetime.fromisoformat(moment).astimezone(_NEW_YORK).date()
            out.append(Event(day, title, "economy", why, "bea.gov"))
    return out


_NY_FED = (
    ("Consumer Price Index", "US inflation (CPI)", "Moves expectations for interest rates."),
    ("Employment Situation", "US jobs report", "The broadest monthly look at the US economy."),
)


def ny_fed_days(page: str, year: int, month: int) -> list[Event]:
    out = []
    for number, body in re.findall(r"<div>(\d\d)\s*<br/?>(.*?)</div>", page, re.S):
        for name, title, why in _NY_FED:
            if f">{name}<" in body:
                out.append(
                    Event(dt.date(year, month, int(number)), title, "economy", why,
                          "newyorkfed.org")
                )
    return out


def _ny_fed(today: dt.date) -> list[Event]:
    base = "https://www.newyorkfed.org/research/calendars"
    later = (today.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
    out = ny_fed_days(_get(f"{base}/nationalecon_cal"), today.year, today.month)
    try:
        page = _get(f"{base}/i-{later:%b%y}.html".lower())
    except httpx.HTTPError:
        return out  # Next month is posted late in this one.
    return out + ny_fed_days(page, later.year, later.month)


def option_expiries(today: dt.date, until: dt.date) -> list[Event]:
    """Third Friday of each month, or the day before when that is a holiday."""
    calendar = get_calendar("XNYS")
    out, first = [], today.replace(day=1)
    while first <= until:
        day = first + dt.timedelta(days=(4 - first.weekday()) % 7 + 14)
        while not calendar.is_trading_day(day):
            day -= dt.timedelta(days=1)
        quarter = first.month % 3 == 0
        out.append(
            Event(day, "US options expiry" + (" (quarterly)" if quarter else ""), "expiry",
                  "Positions are closed or rolled, which can push prices around that day.",
                  "exchange rules")
        )
        first = (first + dt.timedelta(days=32)).replace(day=1)
    return [e for e in out if today <= e.day <= until]


def coin_expiries(today: dt.date, until: dt.date) -> list[Event]:
    """Last Friday of each month, when most Bitcoin and Ether options end."""
    out, first = [], today.replace(day=1)
    while first <= until:
        following = (first + dt.timedelta(days=32)).replace(day=1)
        last = following - dt.timedelta(days=1)
        day = last - dt.timedelta(days=(last.weekday() - 4) % 7)
        quarter = first.month % 3 == 0
        out.append(
            Event(day, "Crypto options expiry" + (" (quarterly)" if quarter else ""), "expiry",
                  "Most Bitcoin and Ether options end that morning, 08:00 UTC.", "Deribit rules")
        )
        first = following
    return [e for e in out if today <= e.day <= until]


_held: dict[str, tuple[float, list[Event]]] = {}


def _cached(name: str, load: Callable[[], list[Event]]) -> list[Event]:
    held = _held.get(name)
    if held is None or time.monotonic() - held[0] > _CACHE:
        held = _held[name] = (time.monotonic(), load())
    return held[1]


def scheduled(
    today: dt.date, until: dt.date, *, euro: bool, coin: bool = False
) -> tuple[list[Event], list[str]]:
    """Events from ``today`` to ``until``, and what could not be found out."""
    loads: dict[str, Callable[[], list[Event]]] = {
        "Federal Reserve": _fed, "Bureau of Economic Analysis": _bea,
        "New York Fed": lambda: _ny_fed(today),
    }
    if euro:
        loads["European Central Bank"] = _ecb
    found, missing = (coin_expiries if coin else option_expiries)(today, until), []
    with ThreadPoolExecutor(len(loads)) as pool:
        jobs = {name: pool.submit(_cached, name, load) for name, load in loads.items()}
        for name, job in jobs.items():
            try:
                found += job.result()
            except Exception as exc:
                log.warning("calendar_failed", calendar=name, error=type(exc).__name__)
                missing.append(f"The {name} calendar could not be read.")
    dated = {(e.day.year, e.day.month) for e in found if e.name == _NY_FED[0][1]}
    month = (today.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
    if month <= until and (month.year, month.month) not in dated and not missing:
        missing.append(f"The {month:%B} dates of US inflation and jobs data are not posted yet.")
    return sorted((e for e in found if today <= e.day <= until), key=lambda e: e.day), missing
