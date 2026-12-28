"""Trading-calendar registry.

Calendars are keyed by exchange code. When ``pandas_market_calendars`` is
installed we take its curated holiday schedule; otherwise we fall back to a
weekday-only calendar and say so in ``coverage_note`` so that downstream
reports can state the limitation rather than imply completeness.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from functools import lru_cache

from dateutil.easter import easter

from app.core.logging import get_logger
from app.core.timeutil import TradingCalendar

log = get_logger(__name__)

# Exchange code -> (pandas_market_calendars name, timezone, open, close)
_EXCHANGE_SPECS: dict[str, tuple[str | None, str, dt.time, dt.time]] = {
    "XNAS": ("NASDAQ", "America/New_York", dt.time(9, 30), dt.time(16, 0)),
    "XNYS": ("NYSE", "America/New_York", dt.time(9, 30), dt.time(16, 0)),
    "XASE": ("NYSE", "America/New_York", dt.time(9, 30), dt.time(16, 0)),
    "ARCX": ("NYSE", "America/New_York", dt.time(9, 30), dt.time(16, 0)),
    "BATS": ("NYSE", "America/New_York", dt.time(9, 30), dt.time(16, 0)),
    "XLON": ("LSE", "Europe/London", dt.time(8, 0), dt.time(16, 30)),
    "XETR": ("XETR", "Europe/Berlin", dt.time(9, 0), dt.time(17, 30)),
    "XPAR": ("EUREX", "Europe/Paris", dt.time(9, 0), dt.time(17, 30)),
    "XTKS": ("JPX", "Asia/Tokyo", dt.time(9, 0), dt.time(15, 0)),
    "XHKG": ("HKEX", "Asia/Hong_Kong", dt.time(9, 30), dt.time(16, 0)),
    "XSWX": ("SIX", "Europe/Zurich", dt.time(9, 0), dt.time(17, 30)),
    "XTSE": ("TSX", "America/Toronto", dt.time(9, 30), dt.time(16, 0)),
    "XASX": ("ASX", "Australia/Sydney", dt.time(10, 0), dt.time(16, 0)),
    "XNSE": ("XNSE", "Asia/Kolkata", dt.time(9, 15), dt.time(15, 30)),
    "XBOM": ("XBOM", "Asia/Kolkata", dt.time(9, 15), dt.time(15, 30)),
    "XCBO": ("NYSE", "America/New_York", dt.time(9, 30), dt.time(16, 15)),
    # US spot energy prices are assessed on New York business days.
    "EIA": ("NYSE", "America/New_York", dt.time(9, 0), dt.time(16, 0)),
}

_EURO_HOURS = (dt.time(9, 0), dt.time(17, 30))
# The rest of the world, where only recent years are ever asked about.
_SUNDAY_TO_THURSDAY = frozenset({6, 0, 1, 2, 3})
_WORLD_SPECS: dict[str, tuple[str | None, str, dt.time, dt.time]] = {
    "XSHG": ("XSHG", "Asia/Shanghai", dt.time(9, 30), dt.time(15, 0)),
    "XSHE": ("XSHG", "Asia/Shanghai", dt.time(9, 30), dt.time(15, 0)),
    "XTAI": ("XTAI", "Asia/Taipei", dt.time(9, 0), dt.time(13, 30)),
    "ROCO": ("XTAI", "Asia/Taipei", dt.time(9, 0), dt.time(13, 30)),
    "XKRX": ("XKRX", "Asia/Seoul", dt.time(9, 0), dt.time(15, 30)),
    "XKOS": ("XKRX", "Asia/Seoul", dt.time(9, 0), dt.time(15, 30)),
    "XSES": ("XSES", "Asia/Singapore", dt.time(9, 0), dt.time(17, 0)),
    "XKLS": ("XKLS", "Asia/Kuala_Lumpur", dt.time(9, 0), dt.time(17, 0)),
    "XIDX": ("XIDX", "Asia/Jakarta", dt.time(9, 0), dt.time(16, 0)),
    "XBKK": ("XBKK", "Asia/Bangkok", dt.time(10, 0), dt.time(16, 30)),
    "XSTC": (None, "Asia/Ho_Chi_Minh", dt.time(9, 0), dt.time(15, 0)),
    "XPHS": ("XPHS", "Asia/Manila", dt.time(9, 30), dt.time(15, 30)),
    "XNZE": ("XNZE", "Pacific/Auckland", dt.time(10, 0), dt.time(16, 45)),
    "XAMS": ("XAMS", "Europe/Amsterdam", *_EURO_HOURS),
    "XBRU": ("XBRU", "Europe/Brussels", *_EURO_HOURS),
    "XLIS": ("XLIS", "Europe/Lisbon", dt.time(8, 0), dt.time(16, 30)),
    "XMAD": ("XMAD", "Europe/Madrid", *_EURO_HOURS),
    "XMIL": ("XMIL", "Europe/Rome", *_EURO_HOURS),
    "XWBO": ("XWBO", "Europe/Vienna", *_EURO_HOURS),
    "XFRA": ("XFRA", "Europe/Berlin", dt.time(8, 0), dt.time(22, 0)),
    "XSTO": ("XSTO", "Europe/Stockholm", *_EURO_HOURS),
    "XOSL": ("XOSL", "Europe/Oslo", dt.time(9, 0), dt.time(16, 30)),
    "XCSE": ("XCSE", "Europe/Copenhagen", dt.time(9, 0), dt.time(17, 0)),
    "XHEL": ("XHEL", "Europe/Helsinki", dt.time(10, 0), dt.time(18, 30)),
    "XDUB": ("XDUB", "Europe/Dublin", dt.time(8, 0), dt.time(16, 30)),
    "XICE": ("XICE", "Atlantic/Reykjavik", dt.time(9, 30), dt.time(15, 30)),
    "XTAL": ("XTAL", "Europe/Tallinn", dt.time(10, 0), dt.time(16, 0)),
    "XATH": ("ASEX", "Europe/Athens", dt.time(10, 0), dt.time(17, 20)),
    "XWAR": ("XWAR", "Europe/Warsaw", dt.time(9, 0), dt.time(17, 5)),
    "XPRA": ("XPRA", "Europe/Prague", dt.time(9, 0), dt.time(16, 25)),
    "XBUD": ("XBUD", "Europe/Budapest", dt.time(9, 0), dt.time(17, 10)),
    "XBSE": ("XBSE", "Europe/Bucharest", dt.time(10, 0), dt.time(18, 0)),
    "XIST": ("XIST", "Europe/Istanbul", dt.time(10, 0), dt.time(18, 0)),
    "XTSX": ("TSX", "America/Toronto", dt.time(9, 30), dt.time(16, 0)),
    "NEOE": ("TSX", "America/Toronto", dt.time(9, 30), dt.time(16, 0)),
    "XMEX": ("XMEX", "America/Mexico_City", dt.time(8, 30), dt.time(15, 0)),
    "BVMF": ("BVMF", "America/Sao_Paulo", dt.time(10, 0), dt.time(18, 0)),
    "XBUE": ("XBUE", "America/Argentina/Buenos_Aires", dt.time(11, 0), dt.time(17, 0)),
    "XSGO": (None, "America/Santiago", dt.time(9, 30), dt.time(16, 0)),
    "XBOG": ("XBOG", "America/Bogota", dt.time(9, 30), dt.time(16, 0)),
    "XSAU": ("XSAU", "Asia/Riyadh", dt.time(10, 0), dt.time(15, 0)),
    "XDFM": ("XDFM", "Asia/Dubai", dt.time(10, 0), dt.time(15, 0)),
    "DSMD": (None, "Asia/Qatar", dt.time(9, 30), dt.time(13, 15)),
    "XKUW": (None, "Asia/Kuwait", dt.time(9, 0), dt.time(13, 0)),
    "XTAE": ("XTAE", "Asia/Jerusalem", dt.time(9, 59), dt.time(17, 25)),
    "XJSE": ("XJSE", "Africa/Johannesburg", dt.time(9, 0), dt.time(17, 0)),
    "OTCM": ("NYSE", "America/New_York", dt.time(9, 30), dt.time(16, 0)),
    # Closes at 23:30 while the US is on summer time.
    "MCX": (None, "Asia/Kolkata", dt.time(9, 0), dt.time(23, 55)),
    # Futures trade almost around the clock; a bar is one exchange day.
    "CMX": ("CMEGlobex_GC", "America/Chicago", dt.time(0, 0), dt.time(16, 0)),
    "NYM": ("CMEGlobex_GC", "America/Chicago", dt.time(0, 0), dt.time(16, 0)),
    "CBT": ("CMEGlobex_GC", "America/Chicago", dt.time(0, 0), dt.time(16, 0)),
    "CME": ("CMEGlobex_GC", "America/Chicago", dt.time(0, 0), dt.time(16, 0)),
    "NYB": ("ICEUS", "America/New_York", dt.time(0, 0), dt.time(18, 0)),
    "CCY": (None, "Europe/London", dt.time(0, 0), dt.time(23, 59)),
}
_WORLD_WEEKS = {"DSMD": _SUNDAY_TO_THURSDAY, "XKUW": _SUNDAY_TO_THURSDAY}

# Venues that never close: a bar is one UTC day, weekends included.
ALWAYS_OPEN = frozenset({"BINANCE", "OKX", "COINGECKO", "CC"})

DEFAULT_EXCHANGE = "XNYS"

_HOLIDAY_RANGE = (dt.date(1990, 1, 1), dt.date(2035, 12, 31))
# Enough for the ten years of prices we keep, and much quicker to work out.
_WORLD_RANGE = (
    dt.date(dt.date.today().year - 11, 1, 1), dt.date(dt.date.today().year + 2, 12, 31)
)
_MONDAY_TO_FRIDAY = frozenset(range(5))


def _load_curated_holidays(
    pmc_name: str, span: tuple[dt.date, dt.date] = _HOLIDAY_RANGE,
) -> tuple[frozenset[dt.date], dict[dt.date, dt.time], frozenset[int]] | None:
    try:
        import pandas_market_calendars as mcal
    except Exception:  # pragma: no cover - optional dependency
        return None
    try:
        cal = mcal.get_calendar(pmc_name)
        sched = cal.schedule(
            start_date=span[0].isoformat(),
            end_date=span[1].isoformat(),
        )
    except Exception as exc:  # pragma: no cover - upstream data issues
        log.warning("calendar_load_failed", calendar=pmc_name, error=str(exc))
        return None

    trading_days = {d.date() for d in sched.index}
    # Riyadh trades on Sundays. A single special Saturday does not make a week.
    on = Counter(d.weekday() for d in trading_days)
    weekdays = frozenset(w for w, n in on.items() if n > len(trading_days) / 50)
    holidays: set[dt.date] = set()
    day = span[0]
    while day <= span[1]:
        if day.weekday() in weekdays and day not in trading_days:
            holidays.add(day)
        day += dt.timedelta(days=1)

    early: dict[dt.date, dt.time] = {}
    tz = cal.tz
    for ts, row in sched.iterrows():
        close_local = row["market_close"].tz_convert(tz)
        early[ts.date()] = close_local.time()
    return frozenset(holidays), early, weekdays


def _euro_holidays() -> frozenset[dt.date]:
    """Days the euro settlement system is closed, by rule rather than by list."""
    out: set[dt.date] = set()
    for year in range(_HOLIDAY_RANGE[0].year, _HOLIDAY_RANGE[1].year + 1):
        sunday = easter(year)
        out |= {sunday - dt.timedelta(days=2), sunday + dt.timedelta(days=1)}
        out |= {dt.date(year, m, d) for m, d in ((1, 1), (5, 1), (12, 25), (12, 26))}
    return frozenset(out)


@lru_cache(maxsize=64)
def get_calendar(exchange: str | None) -> TradingCalendar:
    code = (exchange or DEFAULT_EXCHANGE).upper()
    if code in ALWAYS_OPEN:
        return TradingCalendar(
            name=code,
            timezone="UTC",
            open_time=dt.time(0, 0),
            close_time=dt.time(23, 59, 59),
            weekdays=frozenset(range(7)),
            coverage_note=f"{code} trades every day; each bar is one UTC day.",
        )
    if code == "ECB":
        return TradingCalendar(
            name=code,
            timezone="Europe/Berlin",
            # Rates are set at 14:15 and published around 16:00 local time.
            open_time=dt.time(14, 15),
            close_time=dt.time(16, 0),
            holidays=_euro_holidays(),
            coverage_note="Euro settlement days, on which the ECB publishes reference rates.",
        )
    spec = _EXCHANGE_SPECS.get(code) or _WORLD_SPECS.get(code)
    if spec is None:
        log.info("calendar_unknown_exchange", exchange=code)
        return TradingCalendar(
            name=code,
            timezone="UTC",
            coverage_note=(
                f"No calendar is configured for exchange {code}. Sessions are "
                "approximated as weekdays in UTC; holidays and local hours are "
                "not modelled."
            ),
        )

    pmc_name, tz_name, open_t, close_t = spec
    span = _HOLIDAY_RANGE if code in _EXCHANGE_SPECS else _WORLD_RANGE
    weekdays = _WORLD_WEEKS.get(code, _MONDAY_TO_FRIDAY)
    holidays: frozenset[dt.date] = frozenset()
    early: dict[dt.date, dt.time] = {}
    note = (
        f"Weekday-only approximation for {code}: no curated holiday schedule "
        "is loaded, so exchange holidays are treated as trading days."
    )
    if pmc_name:
        loaded = _load_curated_holidays(pmc_name, span)
        if loaded is not None:
            holidays, early, weekdays = loaded
            note = (
                f"Curated schedule for {code} from pandas_market_calendars "
                f"({pmc_name}) covering {span[0]}..{span[1]}."
            )

    return TradingCalendar(
        name=code,
        timezone=tz_name,
        open_time=open_t,
        close_time=close_t,
        holidays=holidays,
        early_closes=early,
        weekdays=weekdays,
        coverage_note=note,
    )


def known_exchanges() -> list[str]:
    return sorted({*_EXCHANGE_SPECS, *_WORLD_SPECS})
