# The full analysis

One call that looks at a market from every side the platform can measure.

```bash
curl -X POST localhost:8000/api/v1/analysis/full \
  -H 'content-type: application/json' -d '{"symbol": "BTC"}'

curl localhost:8000/api/v1/analysis/BTC-USD/full          # stored data only, now or ?as_of=
curl -X POST localhost:8000/api/v1/research \
  -H 'content-type: application/json' -d '{"symbol": "BTC"}'   # only news and dates
curl localhost:8000/api/v1/psychology/record              # the test of crowd mood
```

| Part | Answers |
|---|---|
| `prediction` | how far it may move, and which way where that was earned ([PREDICTOR.md](PREDICTOR.md)) |
| `methods` | trend, momentum, volatility, extremes, regime, bubble check, risk, the company's accounts |
| `psychology` | what mood the crowd is in, how unusual that is, which crowd habits are present |
| `drivers` | what it moves with, how strongly, how sure that is, and what moved it last month |
| `news` | what was reported, by how many, how it sounds, and what the price did then |
| `events` | results, rate decisions, data releases and options expiries in the next 45 days |
| `points`, `watch`, `summary` | the above in plain sentences |
| `missing` | what could not be had, so what the answer does not cover |

Each point has `leans` (how people usually read it) and `tested` (it improved
forecasts on data it had not seen). **Points are never added up into a call.**
Most of them were tested and did not predict; they explain.

The first call for a market takes about half a minute, because the markets it
depends on are loaded with it. After that it is a few seconds. The nightly job
`refresh_conditions`, or `python -m scripts.seed`, does the loading beforehand.

## Crowd psychology

`app/analysis/psychology.py`

**Mood.** Thirteen gauges, each compared with its own past three years: price
against its average and its high, how many of the past year's buyers are in
profit, how much it swings, volume on rising days, the price of options
protection, puts per call, futures positions, funding rates, shares sold short
and the published Fear & Greed index. Gauges of one kind share one vote. The
average is ranked against its own past again, so 10 means "more fearful than on
9 days in 10" in every market.

**Habits.** Panic selling, lottery buying, chasing, selling winners, trapped
holders, anchoring to old highs and lows, complacency, crowded trades and
short-squeeze risk. Each is a rule in numbers that is met or not.

**Does mood say what comes next? No.** 166 series, run through the same code the
product uses. The slope is the gain, in the market's usual moves, from the most
fearful day to the greediest; p allows for the ten tests.

| Market | Ahead | Before 2024 | 2024-2026 | Signal? |
|---|---|---|---|---|
| Stocks | 5 days | +0.10 (t +0.8, p 0.60) | -0.24 (t -2.2, p 0.08) | no |
| Stocks | 21 days | +0.03 (t +0.2, p 0.91) | -0.37 (t -2.4, p 0.08) | no |
| Indices and funds | 5 days | +0.00 (t +0.0, p 1.00) | -0.37 (t -2.2, p 0.08) | no |
| Indices and funds | 21 days | -0.08 (t -0.7, p 0.60) | -0.58 (t -2.4, p 0.08) | no |
| Crypto | 5 days | +0.15 (t +1.5, p 0.40) | +0.01 (t +0.1, p 0.99) | no |
| Crypto | 21 days | +0.25 (t +1.3, p 0.42) | +0.02 (t +0.1, p 0.99) | no |
| Currencies | 5 days | +0.12 (t +2.1, p 0.33) | -0.04 (t -0.3, p 0.99) | no |
| Currencies | 21 days | +0.20 (t +1.8, p 0.34) | +0.00 (t +0.0, p 0.99) | no |
| Commodities | 5 days | +0.08 (t +1.4, p 0.40) | -0.21 (t -1.3, p 0.41) | no |
| Commodities | 21 days | +0.16 (t +1.1, p 0.45) | -0.26 (t -0.9, p 0.60) | no |

This run had the price gauges and the fear index. Futures positions, puts per
call, the volatility curve and Fear & Greed were tried one by one on data before
2024: 189 tests, 10 beyond two standard errors where luck alone gives about 9,
and none left after correcting for the number of tests.

"Buy when others are fearful" is not in these numbers. In the exam years fear
was followed by somewhat better returns in stocks and indices; before 2024 it
was not. That is what a pattern that comes and goes looks like.

## What it depends on

`app/analysis/drivers.py`; the table of what matters to which market is
`drivers_for` in `app/services/conditions.py`.

Weekly changes against weekly changes of the wider market, interest rates, the
dollar, oil, gold and fear. A driver is called real only if it survives a
correction for testing several at once (Benjamini-Hochberg, 5%) and has the same
sign in both halves of the history. The share each one explains is its Shapley
value, which does not depend on the order they are listed in. Whether a driver
moves *first* is a separate test, on this history only, and is worded as such.

**Coins** are set against Bitcoin, the dollars held in stablecoins, US stocks,
the dollar, gold and interest rates. Their options expire on the last Friday of
the month, not the third.

**Stablecoins** are judged differently: how close the coin is to one dollar and
the furthest it has been. Mood and drivers mean nothing for them and are left
out. The range shows ordinary wobble; it cannot show the peg breaking.

## News and dates

`app/research/`

| Source | Needs | May its results be shown to others? |
|---|---|---|
| EODHD news | `EODHD_API_KEY` beyond the demo symbols | depends on the plan |
| SearXNG | `WEB_SEARXNG_URL` | it is your own server |
| Brave Search | `BRAVE_SEARCH_KEY` | yes, under its terms |
| Google News, Yahoo feeds | on by default | **no, personal use only**: `NEWS_FEEDS_ENABLED=false` |
| Fed, ECB, Bank of England, RBI | nothing | yes |
| SEC filings | a real contact in `SEC_USER_AGENT` | yes |

Every source is asked at once; one that fails is named, not hidden. A story must
name the instrument to count. Headlines about one event are grouped, and
"reported by" counts different publishers. Figures are copied exactly as printed.
Beside each story stands what the price did in the first session that could
react to it.

Nothing found in a headline is opened, followed or obeyed. The addresses asked
are fixed in the code or set by the operator.

**How well tone is read.** By word lists, tested on 2,388 labelled headlines they
were not built on (`scripts/test_tone.py`): right 76% of the time, against 66%
for always saying "neutral". When both the reader and the label take a side, it
is the same side 93% of the time.

**Does the news say what comes next?** On 2021-2023 daily news sentiment for six
instruments it did not: no market or horizon passed two standard errors. News is
here to explain a move and to warn of a date.

Dates come from the Federal Reserve, the ECB, the US Bureau of Economic Analysis
and the New York Fed. The last posts US inflation and jobs dates one month at a
time. Reserve Bank of India decision dates are not covered.

## Not covered

- Accounts and filings are read for companies that report to the US SEC. For
  others, Indian companies included, the analysis says they are missing.
- Options are known through volatility indices and put/call counts, not chains.
- What happens on a blockchain (active addresses, coins moving to exchanges).
  The free sources do not allow commercial use.
- MCX metals other than gold: their contracts are too young to analyse and the
  world price has no free source here. See
  [DATA_SOURCES.md](DATA_SOURCES.md#upstox--india-and-mcx-free).
- Intraday data. Everything here is daily or slower.
