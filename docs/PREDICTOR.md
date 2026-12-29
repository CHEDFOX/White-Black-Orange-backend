# The master predictor

One predictor for stocks, indices, crypto, currencies, commodities and
volatility indices, at 1, 5, 21 and 63 daily bars ahead.

It answers two questions, and it is much better at the first:

- **How far may the price move?** Always answered, as a range that should hold
  8 times in 10.
- **Which way?** Answered only where that passed testing. Today that means
  volatility indices such as the VIX, up to 21 bars ahead. Everywhere else it
  says "no call" and gives plain odds.

## Using it

```bash
# Any symbol. Loads it if it is new, updates its prices, predicts, stores the forecast.
curl -X POST localhost:8000/api/v1/predictions \
  -H 'content-type: application/json' -d '{"symbol": "BTC", "above": 55000}'

# From stored prices only, now or as of a past date
curl localhost:8000/api/v1/predictions/BTC-USD

# Everything that was tested, including what failed
curl localhost:8000/api/v1/predictions/record
```

| Ask for | Example | Needs a key? |
|---|---|---|
| Crypto | `BTC`, `SHIB`, `ETH/USD`, `USDT` | no |
| Currencies | `USDINR`, `EUR/USD` | no |
| Volatility and US indices | `VIX`, `GVZ`, `OVX`, `SPX`, `DJX`, `RUT` | no |
| Oil, gas, gold | `BRENT`, `WTI`, `NATGAS`, `GOLD` | no (gold uses a gold-backed token) |
| US stocks and funds | `AAPL`, `MSFT`, `TSLA`, `AMZN`, `VTI` | others need `EODHD_API_KEY` |
| Indian stocks and indices | `RELIANCE`, `TCS.NS`, `500325.BO`, `NIFTY` | no; private use only |
| MCX futures | `GOLD.MCX`, `CRUDEOIL.MCX` | no; private use only. Forecasts come from the world price |
| US stocks and funds | `AAPL`, `BRK.B`, `VTI` | `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY`, free; private use only |
| Stocks elsewhere | `BMW.XETRA`, `7203.T`, `HSBA.L` | `EODHD_API_KEY` |

If a symbol could mean two things, pass `market` (`BTC` is a coin by default;
`"market": "stock"` asks for the fund). A ticker no stock source has is tried as
a coin, and the answer says so. An instrument needs 260 days of history.

## How it was tested

174 series: 120 Indian stocks picked at random from the 200 most traded at the
time (failed companies included), 5 US stocks and funds, 11 indices, 12 coins,
18 currencies, 4 commodities and 4 volatility indices. Only instruments with a
long enough history are counted.

1. Every choice was made on outcomes before 2024. Each year was predicted by
   weights fitted only on what was already known when that year began.
2. The design was then frozen, and 2024 to 2026 was scored **once**.
3. A skill counts only if it beat its yardstick by at least two standard errors
   in both periods. The code enforces this (`engine.earned`): nobody has to
   remember it.

The yardstick for the range is this platform's random-walk forecast. "Better by"
is the improvement in CRPS, the standard score for a whole distribution.

| Market | Ahead | Range | Better by, before 2024 | Better by, 2024-2026 | 80% range held | Direction |
|---|---|---|---|---|---|---|
| Stocks | 1 day | **passed** | +1.9% | +1.1% | 80% | did not pass |
| Stocks | 5 days | **passed** | +0.9% | +0.5% | 80% | did not pass |
| Stocks | 21 days | did not pass | +0.1% | +0.1% | 82% | did not pass |
| Stocks | 63 days | did not pass | -0.3% | -0.1% | 84% | did not pass |
| Indices and funds | 1 day | **passed** | +2.7% | +1.2% | 79% | did not pass |
| Indices and funds | 5 days | **passed** | +2.2% | +1.4% | 80% | did not pass |
| Indices and funds | 21 days | did not pass | +2.3% | +2.3% | 81% | did not pass |
| Indices and funds | 63 days | did not pass | +2.7% | +3.8% | 86% | did not pass |
| Crypto | 1 day | **passed** | +3.8% | +2.0% | 79% | none offered |
| Crypto | 5 days | **passed** | +2.5% | +1.2% | 79% | none offered |
| Crypto | 21 days | did not pass | +0.6% | +0.0% | 78% | none offered |
| Crypto | 63 days | did not pass | +0.9% | -0.8% | 76% | none offered |
| Currencies | 1 day | **passed** | +1.8% | +1.3% | 81% | none offered |
| Currencies | 5 days | **passed** | +1.5% | +1.0% | 83% | none offered |
| Currencies | 21 days | **passed** | +1.2% | +0.9% | 80% | none offered |
| Currencies | 63 days | **passed** | +1.2% | +1.3% | 79% | none offered |
| Commodities | 1 day | **passed** | +4.3% | +8.4% | 81% | none offered |
| Commodities | 5 days | **passed** | +3.5% | +8.2% | 80% | none offered |
| Commodities | 21 days | **passed** | +3.2% | +8.4% | 81% | none offered |
| Commodities | 63 days | **passed** | +3.1% | +9.0% | 75% | none offered |
| Volatility indices | 1 day | **passed** | +2.6% | +3.0% | 79% | **passed**: right 57% of 397 calls |
| Volatility indices | 5 days | **passed** | +4.5% | +4.4% | 73% | **passed**: right 61% of 244 calls |
| Volatility indices | 21 days | **passed** | +8.2% | +9.2% | 76% | **passed**: right 66% of 325 calls |
| Volatility indices | 63 days | **passed** | +13.7% | +19.3% | 78% | did not pass |
| Other markets | 1 day | **passed** | +2.2% | +1.5% | 81% | none offered |
| Other markets | 5 days | **passed** | +1.2% | +1.0% | 80% | none offered |
| Other markets | 21 days | did not pass | +0.4% | +0.6% | 80% | none offered |
| Other markets | 63 days | did not pass | -0.1% | +0.3% | 80% | none offered |

"Other markets" is each market predicted by a fit that never saw it, which is
the evidence for using it on something new.

Read the table with these in mind:

- **The gains are small.** Half a percent to three percent is typical, more for
  commodities and volatility indices. It is a better range, not foresight.
- **Hit rates are not profit.** The VIX cannot be bought directly, and futures
  on it already price in most of the pull back to normal.
- **5-day volatility-index ranges are a little too narrow**: 73% held, not 80%.
- The coins are ones that still trade today. That could flatter a direction
  call, which is one more reason none is made.

## Coins it had never seen

The predictor learned from 12 large coins that all still trade. To see whether
it holds for the rest, `scripts/test_unseen.py` took coins at random from
every one Binance has ever listed, 61 of 193 since delisted, and predicted 2024
to 2026 with weights fitted only on the training data known before each year.

| Ahead | Coins | Better by | 80% range held | Dead coins | Most coins between |
|---|---|---|---|---|---|
| 1 day | 181 | +2.8% (t 12.1) | 80% | 79% | 77% and 84% |
| 5 days | 181 | +1.7% (t 4.8) | 79% | 78% | 74% and 86% |
| 21 days | 181 | +0.2% (t 0.3) | 79% | 78% | 71% and 86% |
| 63 days | 178 | -1.1% (t -0.8) | 77% | 76% | 66% and 88% |

So the 1-day and 5-day ranges carry over to small coins, and the longer ones are
no better than a plain estimate, as for the large coins.

**Small coins fell more often than they rose** in those years: 38% were higher
21 days later. Leaning down for that reason was tested on 2020-2023, where it
helped only in 2022 and cost in the other three years, so it is not used.

## Indian shares it had never seen

The same exam on shares drawn at random from everything NSE lists
(`--market stock`). The 120 Indian shares used in training were among the most
traded; these are any size, and the two that had been used were taken out.

| Ahead | Shares | Better by | 80% range held | Most shares between |
|---|---|---|---|---|
| 1 day | 97 | +1.7% (t 13.0) | 81% | 76% and 86% |
| 5 days | 97 | +0.9% (t 6.0) | 81% | 71% and 90% |
| 21 days | 97 | +0.3% (t 1.3) | 83% | 74% and 92% |
| 63 days | 96 | -0.7% (t -1.5) | 86% | 72% and 99% |

The list holds only shares that still trade, so the ones that failed are
missing and the real figures are a little worse.

## Two upgrades

Two things known in advance were tested against the plain predictor, on the same
rows and by the same rule: better by two standard errors in both periods.

| Upgrade | Where | Before 2024 | 2024-2026 | Used? |
|---|---|---|---|---|
| **An announced results date** | stocks, 1 day | +1.1% (t 8.3) | +0.8% (t 3.1) | **yes** |
| | stocks, 5 days | +0.7% (t 2.8) | +1.0% (t 1.9) | no, but the wider range is mentioned |
| A results date guessed from past years | stocks, 1 day | +0.3% (t 2.9) | +0.1% (t 0.7) | no, only a warning |
| **What the options market charges for protection** | indices, 1 day | +0.3% (t 5.0) | +0.4% (t 4.6) | **yes** |
| | everywhere else | 15 tests | | no |

The first matters most on the day itself. When results came out inside the day,
a plain 80% range held 31% of the time in the exam; the adjusted one held 77%.
That rests on 4 US companies and 48 results days in the exam, so it is solid in
direction and rough in size. `/predictions/record` has every figure.

## Tried and left out

- **Crowd mood, positioning and news tone as a direction call**: see
  [ANALYSIS.md](ANALYSIS.md). None passed.
- **Rate-decision days**: no reliable extra movement in the markets tested, so
  they are listed as dates to watch and do not widen the range.

- **Ranking stocks against each other** (12-month and 6-month momentum,
  closeness to the 52-week high, low volatility). It worked before 2024 (rank
  correlation 0.064 at 21 days, t 3.0) and faded in the exam (0.031, t 1.4). By
  63 days almost nothing was left.
- **Trend signals** for currencies, commodities and crypto: nothing reliable,
  and in places harmful.
- **Gradient boosting**: no better than the linear fit it was compared with.

## How it works

`app/forecasting/master/`

| File | Holds |
|---|---|
| `markets.py` | the markets, and what each one's central estimate may rest on |
| `features.py` | what is measured from a price history; shared by training and live use |
| `model.py` | features and weights to a distribution |
| `training.py` | fitting, walk-forward, scoring |
| `fear.py`, `reports.py` | the two upgrades |
| `engine.py` | the registered `master` model and the evidence gate |
| `weights.json` | every fitted number, each beside the record it earned |

The range is a ridge regression of coming movement on past movement at speeds
from one week to five years. The shape comes from past outcomes divided by the
range predicted for them, so fat tails are measured rather than assumed.

## Training it again

```bash
python -m scripts.train_master --data DIR --no-exam   # while changing anything
python -m scripts.train_master --data DIR             # once, when finished
```

`DIR` holds one `<market>__<symbol>.csv` per series, with `date`, `close` and
optionally `high` and `low`. The files are not in this repository because most
sources do not allow passing them on.

The upgrades need a second folder, `--conditions DIR`; its layout is described in
`training.py`.

**2024 to 2026 has now been looked at twice**: once for the predictor, once for
the two upgrades, whose design was also frozen beforehand. Changing the design because of the table
above and scoring the same years again would prove nothing. A new design needs
new data: forecasts made through `POST /predictions` are stored and scored as
they fall due, and that record is the next honest test.
