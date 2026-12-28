"""Earnings days: when one is due, and how much more a share moves on it.

A company reports four times a year and its share price moves several times
further that day than on an ordinary one. Everybody knows the day is coming, so
a range that ignores it is wrong in a predictable way.

The arithmetic is additive because variances are: over ``n`` sessions of which
``r`` carry a report, ordinary variance ``v`` per day gives

    v * (n - r) + v * k * r

``k``, the multiplier, comes from the company's own past reports, pulled
towards a typical value while there are few of them. ``v`` is measured after
past report days are scaled down by the same ``k``; counting them as ordinary
would make every other day look wilder than it is.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np

# Typical multiplier, and how many reports of our own it counts as.
TYPICAL_MULTIPLIER = 8.0
_PRIOR_REPORTS = 8.0
# One extraordinary day must not define a company.
_MAX_RATIO = 60.0
_YEAR = 252
# Reports are at least this far apart; closer filings repeat the same one.
_MIN_GAP = 25
# With fewer past reports the next date is not guessed.
MIN_REPORTS = 8
_MIN_ERRORS = 4

_NEW_YORK = ZoneInfo("America/New_York")
_CLOSE = dt.time(16, 0)


class Filing(NamedTuple):
    form: str
    items: str
    accepted_at: dt.datetime


def report_times(filings: Sequence[Filing]) -> list[dt.datetime]:
    """When results came out, from a company's SEC filings.

    Item 2.02 of an 8-K is "results of operations", but some companies also use
    it for delivery or sales counts. The one that matters is the last before
    each quarterly or annual report; after the newest of those, whatever came.
    """
    results = sorted(f.accepted_at for f in filings if f.form == "8-K" and "2.02" in f.items)
    full = sorted(f.accepted_at for f in filings if f.form in ("10-Q", "10-K"))
    if not full:
        return results
    out = set()
    for filed in full:
        before = [
            r for r in results if filed - dt.timedelta(days=45) <= r <= filed + dt.timedelta(days=1)
        ]
        if before:
            out.add(before[-1])
    out.update(r for r in results if r > full[-1] + dt.timedelta(days=1))
    return sorted(out)


def reaction_rows(
    days: Sequence[dt.date], reports: Sequence[dt.datetime]
) -> np.ndarray:
    """Rows of the sessions that first traded on each report."""
    rows: list[int] = []
    stamps = np.asarray(days, dtype="datetime64[D]")
    for moment in sorted(reports):
        local = moment.astimezone(_NEW_YORK)
        first = local.date() + dt.timedelta(days=local.time() >= _CLOSE)
        row = int(np.searchsorted(stamps, np.datetime64(first)))
        if row < len(stamps) and (not rows or row - rows[-1] > _MIN_GAP):
            rows.append(row)
    return np.asarray(rows, dtype=int)


class ReportHistory:
    """What one company's past reports say, readable as of any row."""

    def __init__(self, close: Sequence[float], rows: np.ndarray) -> None:
        self.rows = rows
        ret = np.diff(np.log(np.asarray(close, dtype=float)), prepend=np.nan)
        special = set(rows.tolist())
        ratios = []
        for row in rows:
            usual = [ret[i] ** 2 for i in range(max(1, row - 21), row) if i not in special]
            ratios.append(
                min(ret[row] ** 2 / np.mean(usual), _MAX_RATIO)
                if len(usual) > 10 and np.mean(usual) > 0
                else np.nan
            )
        self._ratios = np.asarray(ratios, dtype=float)
        self._ret = ret

    def multiplier(self, row: int) -> float:
        """``k`` from the reports already seen at ``row``."""
        seen = self._ratios[self.rows <= row]
        seen = seen[~np.isnan(seen)]
        return float(
            (seen.sum() + _PRIOR_REPORTS * TYPICAL_MULTIPLIER) / (len(seen) + _PRIOR_REPORTS)
        )

    def expected(self, row: int, bars: int) -> float:
        """Expected number of report days in the next ``bars`` sessions.

        Companies keep to last year's date give or take a few days. The spread
        of that error in this company's own past turns a guess into odds.
        """
        past = self.rows[self.rows <= row]
        if len(past) < MIN_REPORTS:
            return 0.0
        errors = self._date_errors(past)
        if len(errors) < _MIN_ERRORS:
            return 0.0
        total = 0.0
        for guess in past[-4:] + _YEAR:
            when = guess + errors
            # Not before a quarter has passed, and not already behind us.
            when = when[(when > past[-1] + _MIN_GAP) & (when > row)]
            if len(when) and row - 15 <= guess <= row + bars + 15:
                total += float(np.mean(when <= row + bars))
        return min(total, 1.0 if bars < 60 else 2.0)

    @staticmethod
    def _date_errors(past: np.ndarray) -> np.ndarray:
        """Sessions by which each report missed last year's date."""
        errors = []
        for row in past:
            gaps = row - (past + _YEAR)
            nearest = gaps[np.argmin(np.abs(gaps))]
            # Further off than this, last year's report is missing, not moved.
            if abs(nearest) <= 30:
                errors.append(nearest)
        return np.asarray(errors, dtype=int)

    def ordinary(self, high: np.ndarray, low: np.ndarray, close: np.ndarray):
        """The price path with every report day scaled down to an ordinary one.

        Each is scaled by the multiplier known the day before it.
        """
        ret = np.nan_to_num(self._ret)
        for row in self.rows:
            ret[row] /= np.sqrt(self.multiplier(row - 1))
        path = np.exp(np.cumsum(ret))
        scale = path / close
        return path, high * scale, low * scale


class ReportOutlook(NamedTuple):
    """What is known about a company's reports at the moment of a forecast."""

    history: ReportHistory
    # Sessions until the first one that trades on the announced report: 1 is
    # the next session. None when no date has been announced.
    announced_in: int | None = None


def widen(sigma: np.ndarray, bars: int, reports: np.ndarray, k: np.ndarray) -> np.ndarray:
    """A range for ordinary days, plus the report days expected inside it."""
    return sigma * np.sqrt((bars - reports + reports * k) / bars)
