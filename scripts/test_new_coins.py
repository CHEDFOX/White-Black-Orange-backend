"""Does the forecast hold for coins it has never seen, dead ones included?

    python -m scripts.test_new_coins --data TRAINING_DIR --coins DIR [--fetch 200]

``--fetch`` first downloads that many coins at random from every pair Binance
has traded against USDT, delisted pairs too: judging only what still trades
would flatter any forecast. Each year from 2024 is predicted by weights fitted
on the training folder's outcomes known before it began, so no tested coin and
no later day has taught them anything.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

from app.core.coins import STABLECOINS
from app.core.timeutil import UTC
from app.forecasting.master.markets import Market
from app.forecasting.master.training import (
    HORIZON_BARS,
    equity_premium,
    evidence,
    fit_market,
    load_panel,
    predict,
    rows_for,
)

BINANCE = "https://data-api.binance.vision/api/v3"
# Currencies, gold, retired dollars and tokens that multiply another coin's moves.
_NOT_COINS = STABLECOINS | {
    "EUR", "GBP", "AUD", "TRY", "PAXG", "XAUT", "BUSD", "PAX", "UST", "USTC", "SUSD", "USDS",
    "USDSB", "AEUR", "EURI", "XUSD", "BFUSD", "BKRW", "U",
}
_MULTIPLES = ("UP", "DOWN", "BULL", "BEAR")
YEARS = (2024, 2025, 2026)


def fetch(folder: Path, count: int, seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30) as http, ThreadPoolExecutor(6) as pool:
        listed = http.get(f"{BINANCE}/exchangeInfo").raise_for_status().json()["symbols"]
        coins = sorted(
            s["baseAsset"] for s in listed
            if s["quoteAsset"] == "USDT" and s["baseAsset"].isascii()
            and s["baseAsset"] not in _NOT_COINS and not s["baseAsset"].endswith(_MULTIPLES)
        )
        random.Random(seed).shuffle(coins)

        def history(coin: str) -> tuple[str, list]:
            rows: list = []
            cursor = 0
            while True:
                page = http.get(f"{BINANCE}/klines", params={
                    "symbol": f"{coin}USDT", "interval": "1d", "limit": 1000, "startTime": cursor,
                }).raise_for_status().json()
                rows += page
                if len(page) < 1000:
                    return coin, rows[:-1]  # Today is not over.
                cursor = page[-1][0] + 1

        for coin, rows in pool.map(history, coins[:count]):
            with open(folder / f"crypto__{coin}.csv", "w", newline="") as out:
                write = csv.writer(out)
                write.writerow(("date", "open", "high", "low", "close"))
                for r in rows:
                    write.writerow((dt.datetime.fromtimestamp(r[0] / 1000, tz=UTC).date(), *r[1:5]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--coins", type=Path, required=True)
    parser.add_argument("--fetch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.coins, args.fetch, args.seed)

    taught, asked = load_panel(args.data), load_panel(args.coins)
    seen = {
        s.split("_")[-1].removesuffix("USDT")
        for s in taught.loc[taught["market"] == Market.CRYPTO, "symbol"].unique()
    }
    asked = asked[~asked["symbol"].isin(seen)]
    last = asked.groupby("symbol")["date"].max()
    dead = set(last[last < last.max() - pd.Timedelta(days=30)].index)
    print(f"{asked['symbol'].nunique()} new coins, {len(dead)} of them no longer traded")
    for label, bars in HORIZON_BARS.items():
        rows, tests, parts = rows_for(taught, label), rows_for(asked, label), []
        for year in YEARS:
            start = pd.Timestamp(year, 1, 1)
            model = fit_market(
                rows[rows[f"known_{label}"] < start], Market.CRYPTO, label,
                premium=equity_premium(taught, start),
            )
            parts.append(predict(model, tests[tests["date"].dt.year == year], label))
        scored = pd.concat(parts, ignore_index=True)
        found = evidence(scored, bars)
        gone = scored["symbol"].isin(dead)
        middle = scored.groupby("symbol")["in80"].mean().quantile([0.1, 0.9])
        print(
            f"{label:>4}: {found['series']} coins, {found['forecasts']:,} forecasts; "
            f"better by {found['skill']:+.1%} (t {found['skill_t']:+.1f}); "
            f"80% range held {found['inside_80']:.1%}, "
            f"dead coins {scored.loc[gone, 'in80'].mean():.1%}, "
            f"most coins {middle.iloc[0]:.0%} to {middle.iloc[1]:.0%}; rose {found['rose']:.0%}"
        )


if __name__ == "__main__":
    main()
