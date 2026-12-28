"""Does crowd mood say which way a price goes next?

    python -m scripts.test_psychology --data DIR --conditions DIR

Runs the production gauges over the same files as ``scripts.train_master`` (see
``app/forecasting/master/training.py`` for the layout): price gauges for every
series, plus the fear index where the product uses one. Nothing is fitted, so the
two periods are simply two chances to be wrong: before 2024, and after.

For each market and horizon the return over the next days is regressed on the
mood score. Series that move together are not separate evidence, so errors come
from calendar blocks at least twice the horizon long, over all series at once.
Volatility indices are left out: they are fear gauges, not something with a mood.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from app.analysis.drivers import FALSE_DISCOVERY, false_discovery
from app.analysis.psychology import HORIZONS, MIN_BARS, RECORD_PATH, label_of, measure, mood_history
from app.analysis.registry import MethodInput
from app.forecasting.master.fear import MAX_AGE
from app.forecasting.master.markets import PROFILES, Market
from app.forecasting.master.training import EXAM_START


def scored(path: Path, conditions: Path, chosen: pd.DataFrame) -> pd.DataFrame | None:
    market, symbol = path.stem.split("__", 1)
    raw = pd.read_csv(path, parse_dates=["date"]).drop_duplicates("date").sort_values("date")
    if len(raw) < MIN_BARS or market == Market.VOLATILITY:
        return None
    given = {}
    if symbol in chosen.index and market != Market.FOREX:
        name = chosen.loc[symbol, "index"]
        fear = pd.read_csv(conditions / "fear" / f"{name}.csv", parse_dates=["date"])
        fear = fear[fear["close"] > 0].drop_duplicates("date").set_index("date")["close"]
        given["fear_index"] = tuple(
            fear.sort_index().reindex(raw["date"], method="ffill", tolerance=MAX_AGE)
        )
    data = MethodInput(
        timestamps=tuple(raw["date"].dt.tz_localize("UTC")),
        close=tuple(raw["close"]),
        volume=tuple(raw["volume"]) if "volume" in raw else (None,) * len(raw),
        series=given,
        trading_days_per_year=PROFILES[Market(market)].bars_per_year,
    )
    log = np.log(raw["close"].to_numpy(dtype=float))
    out = pd.DataFrame(
        {"date": raw["date"].to_numpy(), "market": market, "symbol": symbol,
         "score": mood_history(measure(data))["score"].to_numpy()}
    )
    for bars in HORIZONS:
        out[f"y_{bars}"] = np.append(log[bars:] - log[:-bars], np.full(bars, np.nan))
        out[f"known_{bars}"] = raw["date"].shift(-bars).to_numpy()
    return out.dropna(subset=["score"])


def slope(rows: pd.DataFrame, bars: int) -> dict:
    """Percent gained per step from most fearful to greediest, and its t."""
    y = rows[f"y_{bars}"] - rows.groupby("symbol")[f"y_{bars}"].transform("mean")
    # In units of each series' own movement, or the wildest would decide alone.
    y = y / rows.groupby("symbol")[f"y_{bars}"].transform("std")
    x = rows["score"] / 100 - rows.groupby("symbol")["score"].transform("mean") / 100
    beta = float((x * y).sum() / (x * x).sum())
    block = rows["date"].dt.to_period("M").astype(str).to_numpy()
    if bars > 10:
        month = rows["date"].dt.year * 12 + rows["date"].dt.month
        block = (month // 2).to_numpy()
    sums = (x * (y - beta * x)).groupby(block).sum()
    error = math.sqrt((sums**2).sum()) / float((x * x).sum())
    mood = rows["score"].map(label_of)
    base = rows[f"y_{bars}"].groupby(rows["symbol"]).transform("mean")
    after = (rows[f"y_{bars}"] - base).groupby(mood).mean()
    return {
        "days": len(rows),
        "slope": round(beta, 3),
        "t": round(beta / error, 2),
        "extra_after": {k: round(100 * float(v), 2) for k, v in after.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RECORD_PATH)
    args = parser.parse_args()

    chosen = pd.read_csv(args.conditions / "fear_map.csv").set_index("symbol")
    parts = [scored(p, args.conditions, chosen) for p in sorted(args.data.glob("*__*.csv"))]
    panel = pd.concat([p for p in parts if p is not None], ignore_index=True)

    results = []
    for market, rows in panel.groupby("market"):
        for bars in HORIZONS:
            known = rows.dropna(subset=[f"y_{bars}"])
            entry = {
                "market": market, "bars": bars, "series": int(rows["symbol"].nunique()),
                "before": slope(known[known[f"known_{bars}"] < EXAM_START], bars),
                "exam": slope(known[known["date"] >= EXAM_START], bars),
            }
            results.append(entry)
    for period in ("before", "exam"):
        p = np.array([math.erfc(abs(r[period]["t"]) / math.sqrt(2)) for r in results])
        for r, adjusted in zip(results, false_discovery(p), strict=True):
            r[period]["p_adjusted"] = round(float(adjusted), 4)
    for r in results:
        b, e = r["before"], r["exam"]
        r["passed"] = bool(
            b["slope"] * e["slope"] > 0
            and max(b["p_adjusted"], e["p_adjusted"]) <= FALSE_DISCOVERY
        )
        print(f"{r['market']:11}{r['bars']:3}d  before {b['slope']:+.3f} (t{b['t']:+.1f}, "
              f"p {b['p_adjusted']:.2f})  exam {e['slope']:+.3f} (t{e['t']:+.1f}, "
              f"p {e['p_adjusted']:.2f})  {'PASSED' if r['passed'] else 'no'}  "
              f"{b['extra_after']}")
    args.out.write_text(json.dumps(
        {"exam_start": str(EXAM_START.date()), "series": int(panel["symbol"].nunique()),
         "tests": results}, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
