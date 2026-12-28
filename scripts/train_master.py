"""Fit the master predictor and write its weights with their track record.

    python -m scripts.train_master --data DIR                 # walk-forward, exam, final weights
    python -m scripts.train_master --data DIR --no-exam       # while changing the model
    ... --conditions DIR                                      # also the fear and earnings upgrades

``DIR`` holds one CSV per series, ``<market>__<symbol>.csv`` (see
``app/forecasting/master/training.py``). The exam is meant to be read once per
design: tuning on its result turns it into training data.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from app.forecasting.master import training as t
from app.forecasting.master.markets import PROFILES, SHARED_MARKETS, Market
from app.forecasting.master.model import WEIGHTS_PATH

# First year each market has enough past to learn from.
FIRST_YEAR = {
    Market.STOCK: 2005, Market.INDEX: 1995, Market.CRYPTO: 2020, Market.FOREX: 2004,
    Market.COMMODITY: 1995, Market.VOLATILITY: 1997,
}

_panel: pd.DataFrame
_reports: dict


def _load(panel: pd.DataFrame, reports: dict) -> None:
    global _panel, _reports
    _panel, _reports = panel, reports


def _periods(label: str, exam: bool) -> list[tuple[str, pd.DataFrame, int | None, int]]:
    """The two tests: name, what may be seen, first year (None: the market's own), last."""
    before = _panel[_panel[f"known_{label}"] < t.EXAM_START]
    exam_year, last_year = t.EXAM_START.year, int(_panel["date"].max().year)
    out: list = [("before", before, None, exam_year - 1)]
    return [*out, ("exam", _panel, exam_year, last_year)] if exam else out


def _fear(job: tuple[Market, str, bool]) -> tuple[Market, str, dict]:
    market, label, exam = job
    return market, label, {
        name: t.upgrade_evidence(
            t.with_fear(data, market, label, first=first or 2006, last=last),
            t.HORIZON_BARS[label],
        )
        for name, data, first, last in _periods(label, exam)
    }


def _report_days(job: tuple[str, bool, bool]) -> tuple[str, str, dict]:
    label, announced, exam = job
    record = {
        name: t.upgrade_evidence(
            t.with_reports(
                data, _reports, label, first=first or 2010, last=last, announced=announced
            ),
            t.HORIZON_BARS[label],
        )
        for name, data, first, last in _periods(label, exam)
    }
    return label, "announced" if announced else "expected", record


def _one(job: tuple[Market, str, bool]) -> tuple[Market, str, dict]:
    market, label, exam = job
    bars = t.HORIZON_BARS[label]
    resolved = _panel[f"known_{label}"] < t.EXAM_START
    before = _panel[resolved]
    exam_year, last_year = t.EXAM_START.year, int(_panel["date"].max().year)
    out: dict = {}
    if market is Market.OTHER:
        # Each market in turn, forecast by a fit that never saw it.
        runs = {
            name: [
                t.unseen_market(data, m, label, first=first or FIRST_YEAR[m], last=last)
                for m in SHARED_MARKETS
            ]
            for name, data, first, last in (
                ("before", before, None, exam_year - 1),
                *((("exam", _panel, exam_year, last_year),) if exam else ()),
            )
        }
        out = {k: t.evidence(pd.concat(v, ignore_index=True), bars) for k, v in runs.items()}
        out["each"] = {
            m: round(t.gain(r, "score", "score_old", bars)[0], 4)
            for m, r in zip(SHARED_MARKETS, runs["exam" if exam else "before"], strict=True)
        }
        return market, label, out
    first = FIRST_YEAR[market]
    scored = t.walk_forward(before, market, label, first=first, last=exam_year - 1)
    out["before"] = t.evidence(scored, bars)
    if exam:
        scored = t.walk_forward(_panel, market, label, first=exam_year, last=last_year)
        out["exam"] = t.evidence(scored, bars)
    return market, label, out


def _show(title: str, record: dict) -> None:
    for name, e in record.items():
        if e["forecasts"]:
            days = (
                f"; {e['report_windows']} windows with a report: 80% held "
                f"{e['report_inside_80']:.0%}, was {e['report_inside_80_before']:.0%}"
                if "report_windows" in e else ""
            )
            print(
                f"{title:28s} {name:6s} n={e['forecasts']:6d} sharper {e['sharper']:+.2%} "
                f"(t{e['sharper_t']}), 80% held {e['inside_80']:.1%}{days}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--conditions", type=Path)
    parser.add_argument("--no-exam", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH)
    args = parser.parse_args(argv)

    panel = t.load_panel(args.data)
    exam = not args.no_exam
    reports: dict = {}
    if args.conditions:
        panel = t.add_fear(panel, args.conditions)
        reports = t.load_reports(args.data, args.conditions)
    jobs = [(m, label, exam) for m in PROFILES for label in t.HORIZON_BARS]
    fear_jobs = [j for j in jobs if j[0] in t.FEAR_MARKETS] if args.conditions else []
    report_jobs = [
        (label, announced, exam) for label in t.REPORT_HORIZONS for announced in (True, False)
    ] if reports else []
    with ProcessPoolExecutor(args.workers, initializer=_load, initargs=(panel, reports)) as pool:
        plain, fear_runs, report_runs = (
            pool.map(_one, jobs), pool.map(_fear, fear_jobs), pool.map(_report_days, report_jobs)
        )
        results, fear_results, report_results = list(plain), list(fear_runs), list(report_runs)

    weights: dict = {
        "version": t.today(),
        "exam_start": str(t.EXAM_START.date()),
        "data_through": str(panel["date"].max().date()),
        "series": panel.groupby("market")["symbol"].nunique().to_dict(),
        "markets": {},
    }
    premium = t.equity_premium(panel, panel["date"].max())
    for market, label, record in results:
        model = t.fit_market(t.rows_for(panel, label), market, label, premium=premium)
        assert model is not None
        weights["markets"].setdefault(str(market), {})[label] = {
            "fit": model.as_dict(), "evidence": record,
        }
        for name in ("before", "exam"):
            e = record.get(name)
            if e and e["forecasts"]:
                print(
                    f"{market:10s} {label:3s} {name:6s} n={e['forecasts']:6d} "
                    f"range+centre {e['skill']:+.1%} (t{e['skill_t']}) "
                    f"direction {e['direction_skill']:+.2%} (t{e['direction_t']}) "
                    f"right {e['direction_hit_rate']} of {e['direction_calls']}, rose {e['rose']}; "
                    f"80% held {e['inside_80']:.1%}, 90% held {e['inside_90']:.1%}"
                )
        if "each" in record:
            print(f"{'':10s} {label:3s} by market never seen: {record['each']}")
    for market, label, record in fear_results:
        model = t.fit_market(
            t.rows_for(panel, label), market, label, premium=premium, use_fear=True
        )
        assert model is not None
        weights["markets"][str(market)][label]["fear"] = {
            "fit": model.as_dict(), "evidence": record,
        }
        _show(f"{market:10s} {label:3s} fear", record)
    for label, dates, record in report_results:
        weights.setdefault("reports", {}).setdefault(label, {})[dates] = record
        _show(f"reports {label:3s} {dates}", record)
    if not args.no_exam:
        args.out.write_text(json.dumps(weights, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
