"""Does the forecast hold for coins and Indian shares it has never seen?

    python -m scripts.test_unseen --data TRAINING_DIR --unseen DIR [--market stock] [--fetch 200]

``--fetch`` first downloads that many at random. Coins come from every pair
Binance has traded against USDT, delisted ones too: judging only what still
trades would flatter any forecast. Shares come from everything NSE lists today,
so the ones that failed are missing. Each year from 2024 is predicted by
weights fitted on the training folder's outcomes known before it began, so
nothing tested here and no later day has taught them anything.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import httpx
import pandas as pd

from app.core.coins import STABLECOINS
from app.core.timeutil import UTC, now_utc
from app.db.models.enums import InstrumentType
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
from app.providers.upstox import UpstoxProvider

BINANCE = "https://data-api.binance.vision/api/v3"
# Currencies, gold, retired dollars and tokens that multiply another coin's moves.
_NOT_COINS = STABLECOINS | {
    "EUR", "GBP", "AUD", "TRY", "PAXG", "XAUT", "BUSD", "PAX", "UST", "USTC", "SUSD", "USDS",
    "USDSB", "AEUR", "EURI", "XUSD", "BFUSD", "BKRW", "U",
}
_MULTIPLES = ("UP", "DOWN", "BULL", "BEAR")
YEARS = (2024, 2025, 2026)


class OneOff(UpstoxProvider):
    # One call a share, once: far inside the 2,000 Upstox allows in half an hour.
    calls_per_minute = 300


def fetch_shares(folder: Path, count: int, seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    source = OneOff()
    shares = sorted(
        (i.symbol, i.provider_symbol) for i in source.listed("NSE")
        if i.instrument_type == InstrumentType.EQUITY
    )
    random.Random(seed).shuffle(shares)
    end = now_utc().date()

    def history(item):
        name, key = item
        return name, source.daily(key, end - dt.timedelta(days=3650), end)

    with ThreadPoolExecutor(4) as pool:
        for name, rows in pool.map(history, shares[:count]):
            with open(folder / f"stock__{name}.csv", "w", newline="") as out:
                write = csv.writer(out)
                write.writerow(("date", "open", "high", "low", "close"))
                write.writerows((r.day, r.open, r.high, r.low, r.close) for r in sorted(rows))


def fetch_coins(folder: Path, count: int, seed: int) -> None:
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
    parser.add_argument("--unseen", type=Path, required=True)
    parser.add_argument("--market", type=Market, default=Market.CRYPTO,
                        choices=[Market.CRYPTO, Market.STOCK])
    parser.add_argument("--fetch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    if args.fetch:
        fetch = fetch_coins if args.market is Market.CRYPTO else fetch_shares
        fetch(args.unseen, args.fetch, args.seed)

    _, asked, dead = panels(args.data, args.unseen, args.market)
    print(f"{asked['symbol'].nunique()} never seen, {len(dead)} of them no longer traded")
    job = partial(score, args.data, args.unseen, args.market)
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(job, HORIZON_BARS):
            print(line)


def panels(data: Path, unseen: Path, market: Market) -> tuple[pd.DataFrame, pd.DataFrame, set]:
    """What the weights learn from, what they are tested on, and which of that died."""
    taught, asked = load_panel(data), load_panel(unseen)
    seen = {
        s.split("_")[-1].removesuffix("USDT")
        for s in taught.loc[taught["market"] == market, "symbol"].unique()
    }
    # RELIANCE.NS was taught as RELIANCE.
    asked = asked[~asked["symbol"].str.removesuffix(".NS").isin(seen)]
    last = asked.groupby("symbol")["date"].max()
    return taught, asked, set(last[last < last.max() - pd.Timedelta(days=30)].index)


def score(data: Path, unseen: Path, market: Market, label: str) -> str:
    taught, asked, dead = panels(data, unseen, market)
    rows, tests, parts = rows_for(taught, label), rows_for(asked, label), []
    for year in YEARS:
        start = pd.Timestamp(year, 1, 1)
        model = fit_market(
            rows[rows[f"known_{label}"] < start], market, label,
            premium=equity_premium(taught, start),
        )
        parts.append(predict(model, tests[tests["date"].dt.year == year], label))
    scored = pd.concat(parts, ignore_index=True)
    found = evidence(scored, HORIZON_BARS[label])
    gone = scored["symbol"].isin(dead)
    middle = scored.groupby("symbol")["in80"].mean().quantile([0.1, 0.9])
    return (
        f"{label:>4}: {found['series']} series, {found['forecasts']:,} forecasts; "
        f"better by {found['skill']:+.1%} (t {found['skill_t']:+.1f}); "
        f"80% range held {found['inside_80']:.1%}, "
        + (f"dead ones {scored.loc[gone, 'in80'].mean():.1%}, " if gone.any() else "")
        + f"most {middle.iloc[0]:.0%} to {middle.iloc[1]:.0%}; rose {found['rose']:.0%}"
    )


if __name__ == "__main__":
    main()
