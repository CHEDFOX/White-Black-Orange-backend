# Data sources

Four real sources, all verified working, plus a synthetic provider for tests.
Each entry states what it provides, its licensing posture, and what it cannot
do. The same information is served from `GET /api/v1/data-sources`, so a client
can display the caveats alongside the data.

## EODHD — primary market data

**Serves:** daily and intraday OHLCV, raw and adjusted; splits and dividends
with declaration dates; fundamentals; a delayed quote.

**Why it is the default:** an officially documented REST API with a published
free tier, which makes its licensing posture far clearer than a scraped browser
endpoint. The literal token `demo` serves a fixed symbol set, so a fresh
checkout has real market data with no signup.

**Demo token coverage:** `AAPL.US`, `MSFT.US`, `TSLA.US`, `AMZN.US`, `VTI.US`,
`BTC-USD.CC`, `EURUSD.FOREX`. Anything else returns 403, and the adapter says
so rather than reporting a bare failure. Set `EODHD_API_KEY` for full coverage.

**Point-in-time:** prices yes, by a property of the data — a bar is immutable
once its session closes. Fundamentals no: the endpoint returns latest-restated
figures, which is why SEC EDGAR carries that workload instead.

**Licensing:** free and paid tiers; redistribution requires a commercial
agreement. Attribution required.

**Caveats:**
- Adjusted closes use EODHD's own methodology; the raw series is stored
  alongside so any adjustment can be recomputed.
- Daily bar timestamps are derived from the exchange calendar — the API returns
  only a date.
- The `demo` token's symbol limit, above.

## SEC EDGAR — fundamentals, filings, instrument universe

**Serves:** XBRL company facts with per-filing provenance; filing metadata with
exact acceptance timestamps; a 10,444-symbol CIK↔ticker universe.

**Why it carries fundamentals:** `companyfacts` returns every reported value
*together with the filing that reported it and the date it was filed*, so a
restated period appears once per filing. Selecting the newest row whose filing
date precedes a cutoff yields the figure a reader genuinely had. That is a
property no commercial fundamentals feed in this price bracket offers.

**Point-in-time:** yes, genuinely. See
[POINT_IN_TIME.md](POINT_IN_TIME.md#fundamentals--genuinely-pit-correct).

**Licensing:** US government work, public domain. The SEC requires a
descriptive `User-Agent` with real contact details and a request rate at or
below 10/s; both are enforced in the adapter. Set `SEC_USER_AGENT`.

**Caveats:**
- SEC registrants only: US-listed issuers and foreign private issuers that file
  with the SEC. Non-US listings are not covered.
- XBRL facts begin around 2009; earlier filings are text-only.
- Issuers use different `us-gaap` concepts for the same economic quantity, so
  the concept mapping is explicit, ordered by preference, and incomplete rather
  than guessed.

## FRED / ALFRED — macro series

**Serves:** twelve curated series across rates, inflation, employment, growth,
risk, credit, currency and commodities, each with its documented publication
cadence.

**Point-in-time:** **only with `FRED_API_KEY`.** Without one, the keyless CSV
endpoint serves the latest revision and silently ignores `vintage_date`
(verified). The adapter raises rather than serving a revised figure as a
vintage, and every stored series carries `has_vintages=False` so each PIT read
discloses it. A free key turns on real ALFRED vintages.

**Licensing:** mostly US federal government works in the public domain; some
third-party series carry their own terms. Attribution required.

## Yahoo Finance chart endpoint — fallback only

**Serves:** daily and intraday OHLCV, splits and dividends.

**Status:** `official_api=False`, `redistribution_allowed=False`. It is an
undocumented endpoint used by Yahoo's own web client. It requires no
credential, which makes it usable for development, and it is **not a licensed
redistribution feed**.

**Covers** almost every exchange in the world, and the adapter knows their
calendars, price units (pence, cents) and the delay Yahoo publishes for each.

**Turns programs away.** In December 2026 it answered 429 to this app, to an
honest client name and to a plain Python client, on the first call. After a
refusal the adapter leaves it alone for ten minutes. Do not count on it. The
adapter has introduced itself as a browser since it was first written, which no
longer helps; do not go further in that direction to get past the refusal.

**Not for showing to others.** Yahoo's help page says: "You must not
redistribute information displayed on or provided by Yahoo Finance."

**Use a licensed provider in production.** Add a key and list the provider
ahead of `yahoo_chart` in `MARKET_DATA_PROVIDERS`; the analysis engines do not
change.

## Key-free daily sources — crypto, currencies, indices, energy

`app/providers/open_data.py`. Daily bars only.

| Key | Serves | Terms |
|---|---|---|
| `binance` | crypto against USDT | Binance's terms of use |
| `okx_spot` | coins Binance lacks or has only just listed | OKX's terms of use |
| `coingecko` | small coins, and stablecoins in real dollars; one year back | **free plan is for personal use**; `COINGECKO_API_KEY` raises its limits |
| `ecb` | pairs among about 30 currencies | free to reuse, naming the ECB |
| `cboe` | VIX, VIX3M, VXD, RVX, GVZ, OVX, SPX, DJX, RUT | **showing it to other people needs a Cboe licence** |
| `eia` | Brent, WTI, Henry Hub gas | public domain, read from a GitHub mirror |

Before putting any of this, or EODHD's data, in front of users, check that
source's licence for display. `GET /data-sources` carries the summary of each.

## Key-free published series — rates, positions, fear

`app/providers/open_series.py`. Stored as macro series, dated by event and by
when they became public.

| Key | Serves | Terms |
|---|---|---|
| `treasury` | US 3-month, 2-year, 10-year rates; 10-year after inflation | public domain |
| `cftc` | speculators' net futures positions, weekly | public domain |
| `finra` | days needed to buy back shares sold short, twice a month | redistribution restricted |
| `cboe_pc` | equity puts per call | **showing it to other people needs a Cboe licence** |
| `crypto_fg` | Crypto Fear & Greed | free, crediting alternative.me beside it |
| `defillama` | dollars held in stablecoins | free public API |
| `okx` | funding rates, three months back | OKX's terms of use |

News and calendars are in [ANALYSIS.md](ANALYSIS.md#news-and-dates).

A coin is taken from the first source that still trades it and has enough
history. Delisted pairs, renamed tickers (TON is now GRAM) and namesakes with a
famous ticker are recognised, because each would give a confident answer about
the wrong thing.

## Upstox — India and MCX, free

`app/providers/upstox.py`. NSE and BSE shares and funds, the main Indian
indices, and MCX futures: daily history and today's price.

| | |
|---|---|
| History | shares and indices ten years; an MCX contract only since it was listed, about half a year for gold |
| Adjusted for | splits and bonus shares, not dividends |
| Checked | all 2,814 regular NSE shares are listed; 120 drawn at random matched NSE's own file for 24 December 2026 exactly, open, high, low and close |
| Key | it answers without one today, but its documentation asks for one: set `UPSTOX_ANALYTICS_TOKEN`, free, read-only, valid a year |
| Limits | 500 calls a minute, 2,000 in half an hour |

**Private use only.** Upstox's usage policy does not allow showing its prices to
users of an app or website, whether they pay or not. Remove `upstox` from
`MARKET_DATA_PROVIDERS` before serving other people.

Its copies of foreign indices and oil are not used: only 78 to 90% of their
closes matched a second source, and some are stamped on weekends.

`GOLD.MCX` means the nearest contract with more than five days left. Forecasts
need 260 days, which no MCX contract has, so they are made from the world price
and say so. That covers gold, crude oil and natural gas; the other metals have
no free world price here.

## Alpaca — US shares, free key

`app/providers/alpaca.py`. Switched on when both `ALPACA_API_KEY_ID` and
`ALPACA_API_SECRET_KEY` are set. A paper (practice) account is enough and needs
only an email address.

| | |
|---|---|
| History | since 2016, from all US exchanges, once it is 15 minutes old; raw or adjusted for splits and dividends |
| Live | the last trade on one exchange, IEX. Current, but quiet shares can go minutes without one, and its volume is left out because it is a small part of the whole |
| Limits | 200 calls a minute; this app keeps to 150 |
| Also settles | whether a ticker is a US share at all, which Yahoo's silence used to leave open |

**Private, non-commercial use only,** and its agreement does not allow passing
prices on or using them to train an AI model. So `app/forecasting/master` must
not be refitted on Alpaca's prices; forecasting from them is ordinary use.

Tested against the replies in Alpaca's own documentation. It has **not been run
with a real key yet**: how share classes are written (`BRK.B`) is the first
thing to check.

## Twelve Data — live currencies, free key

`app/providers/twelvedata.py`. Switched on when `TWELVEDATA_API_KEY` is set. It
gives the live price for currencies whose history comes from the ECB, the whole
history for the 1,300 pairs the ECB does not publish, and US shares when Alpaca
has no key.

| | |
|---|---|
| Limits | 8 calls a minute and 800 a day. A price is held for a minute, so one pair can be watched for about 13 hours a day |
| When used up | the last official daily rate is given and called that |
| Checked | with its public demo key in US trading hours: Apple and EUR/USD live; the ECB's rate was inside the day's range on 99.8% of days since 2016 |
| Not checked | whether the free key includes every pair, USD/INR among them: the demo key has only a few |

**Private use only.** Its help page allows a chart that only you see; showing
the prices to other people needs a business plan.

## Which free source covers which market

Checked in December 2026. "Show" means showing the prices to users of an app.

| Market | Live | Past | Free source | Show |
|---|---|---|---|---|
| Crypto | yes | yes | Binance, OKX, CoinGecko | not clearly allowed: read their terms |
| India: NSE, BSE | yes | ten years | Upstox | no |
| India: MCX | yes | the contract's own life | Upstox | no |
| Currencies, 30 of them | daily | yes | ECB | yes, naming the ECB |
| Currencies, 1,300 pairs | yes | yes | Twelve Data, free key | no |
| Oil and gas | days late | yes | EIA | yes |
| VIX and US indices | daily | yes | Cboe | no |
| US shares | IEX only | since 2016 | Alpaca, free key | no |
| Shares elsewhere | 15 min late | one year | EODHD free key, 20 calls a day; too short to forecast from | no |

No free source was found that gives long history for shares in every country and
answers programs. EODHD's personal plan is the cheapest one that does, but its
list of exchanges does not show India.

`GET /market-data/{symbol}/live` says for each price how old it is and whether
it may be shown to others. When nothing live answers it gives the last daily
close and says that.

## Fixture provider — tests only

Deterministic synthetic data from a seeded PRNG, with injectable gaps,
duplicates and structurally broken bars. Its data-source row is created with
`classification='synthetic'`, and `exclude_synthetic` keeps it out of every
production read — asserted by
`test_synthetic_bars_are_excluded_from_production_reads`.

It exists because a validator only ever shown clean data is untested. The
defects it injects are what the validation suite catches.

## Not reachable from this build

- **Stooq** — the egress policy in the build environment resets the connection.
  No adapter is included; writing one against an unreachable host would be
  untested code.

## Not ingested at all

These are absences with consequences, so they are listed rather than left to be
discovered:

| Missing | What it costs |
|---|---|
| Options chains | implied-vs-realised volatility only for markets with a volatility index |
| Margin debt, retail flows | no measure of borrowed or retail money outside crypto funding |
| Index constituents, point-in-time | a historical index comparison would be survivorship-biased, so none is offered |
| Analyst estimates | no beat/miss reconstruction |
| Full news text | headlines and summaries are searched live and not stored |
| Trades and quotes (L1/L2) | no spread or microstructure measures |

The bubble assessment reports each unavailable signal with its reason and
excludes it from the score's denominator, so a low score from six evaluable
signals is never presented as a low score from ten.

## Adding a provider

Implement `MarketDataProvider` in `app/providers/`, declare a
`ProviderCapabilities` (including an honest `supports_point_in_time`), register
it in `app/providers/registry.py` with a credential check, and add it to
`MARKET_DATA_PROVIDERS`. Nothing in `analysis/` or `forecasting/` changes.

A contract test in `tests/integration/test_providers_live.py` is expected. It
should assert the *shape* of the response, not its values: "the adjusted series
is continuous across a known split" is a contract worth protecting, while "the
close on this date is 182.63" is a brittle assertion against a vendor's
back-adjustment.
