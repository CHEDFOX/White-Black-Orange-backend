"""Fit the master predictor and write its weights with their track record.

    python -m scripts.train_master --data DIR                 # walk-forward, exam, final weights
    python -m scripts.train_master --data DIR --no-exam       # while changing the model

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


def _load(panel: pd.DataFrame) -> None:
    global _panel
    _panel = panel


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--no-exam", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=WEIGHTS_PATH)
    args = parser.parse_args(argv)

    panel = t.load_panel(args.data)
    jobs = [(m, label, not args.no_exam) for m in PROFILES for label in t.HORIZON_BARS]
    with ProcessPoolExecutor(args.workers, initializer=_load, initargs=(panel,)) as pool:
        results = list(pool.map(_one, jobs))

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
    if not args.no_exam:
        args.out.write_text(json.dumps(weights, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
