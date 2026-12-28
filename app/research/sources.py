"""Where headlines and filings are looked for.

Every source is a function from a :class:`Question` to stories. The hosts are
fixed here or set by the operator; nothing found in a story is ever opened, so
a headline cannot send the server anywhere.
"""

from __future__ import annotations

import datetime as dt
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

import httpx

from app.core.coins import COIN_NAMES, coin_of
from app.core.config import settings
from app.core.logging import get_logger
from app.core.timeutil import UTC
from app.forecasting.master.markets import Market
from app.providers.eodhd import EodhdProvider
from app.providers.registry import active_provider_keys, get_provider
from app.research.reading import Story, clean

log = get_logger(__name__)

_MAX_FEED_BYTES = 3_000_000


@dataclass(frozen=True)
class Question:
    """What to look for, worked out once per instrument."""

    market: Market
    # Names a story must use to count as being about it.
    names: tuple[str, ...]
    searches: tuple[str, ...]
    since: dt.datetime
    country: str = "US"
    ticker: str = ""
    eodhd_symbol: str = ""
    central_banks: tuple[str, ...] = field(default=())


_LEGAL_TAIL = re.compile(
    r"[,.]?\s+(inc|incorporated|corp|corporation|company|co|ltd|limited|plc|sa|ag|nv|se|"
    r"holdings?|group|class [a-c]|common stock|adr|the)\.?$", re.I,
)
# Added to a name only so that a search finds the coin and not its namesake.
_WORD = re.compile(r" (crypto|coin|stablecoin)$")
_MONEY = {
    "USD": ("dollar", "fed"), "EUR": ("euro", "ecb"), "GBP": ("pound", "boe"),
    "INR": ("rupee", "rbi"), "JPY": ("yen", ""), "CHF": ("franc", ""), "CNY": ("yuan", ""),
    "AUD": ("Australian dollar", ""), "CAD": ("Canadian dollar", ""),
}
_GOODS = {
    "BRENT": ("Brent", "crude", "oil price", "oil prices"),
    "WTI": ("WTI", "crude", "oil price", "oil prices"),
    "NATGAS": ("natural gas", "Henry Hub"),
    "XAUUSD": ("gold", "bullion"), "PAXG-USD": ("gold", "bullion"), "XAGUSD": ("silver",),
}
_INDICES = {
    "SPX": ("S&P 500", "Wall Street"), "DJX": ("Dow Jones", "Dow"),
    "RUT": ("Russell 2000", "small caps"), "VIX": ("VIX", "volatility index", "fear gauge"),
}


def short_name(name: str) -> str:
    """'Apple Inc.' the way a headline says it: 'Apple'."""
    while (shorter := _LEGAL_TAIL.sub("", name).strip()) != name and len(shorter) > 1:
        name = shorter
    return name


def question_for(
    market: Market, symbol: str, name: str, since: dt.datetime, *, country: str | None = None
) -> Question:
    code = symbol.upper()
    names: tuple[str, ...]
    searches: tuple[str, ...]
    banks: tuple[str, ...] = ("fed",)
    if market is Market.CRYPTO:
        coin = coin_of(code)
        # A source that knows the coin's name gives it; the others repeat the ticker.
        given = "" if name.endswith("in US dollars") else name
        said = COIN_NAMES.get(coin) or given
        names = tuple(dict.fromkeys((_WORD.sub("", said) or coin, coin)))
        # Many tickers are also words, so the search says it is about crypto.
        searches = (said or f"{coin} crypto", f"{said or coin} crypto regulation OR ETF OR hack")
        banks = ()
    elif market is Market.FOREX and len(code) == 6:
        base, quote = code[:3], code[3:]
        words = [_MONEY.get(c, (c, "")) for c in (base, quote)]
        names = (f"{base}/{quote}", code, *(w for w, _ in words if w != "dollar"))
        searches = (f"{base}/{quote}", f"{names[-1]} currency central bank")
        banks = tuple(b for _, b in words if b)
    elif code in _GOODS:
        names = _GOODS[code]
        searches = (f"{names[0]} price", f"{names[0]} supply demand")
    elif code in _INDICES:
        names = _INDICES[code]
        searches = (names[0],)
    else:
        brief = short_name(name)
        names = tuple(dict.fromkeys((brief, code) if len(code) > 2 else (brief,)))
        searches = (f'"{brief}" stock', f'"{brief}" earnings OR guidance OR regulator OR lawsuit')
        banks = ()
    return Question(
        market, names, searches, since,
        country="IN" if (country or "").upper() in ("IN", "IND", "INDIA") else "US",
        ticker=code if market is Market.STOCK else "",
        central_banks=banks,
    )


def _fetch(url: str, params: dict | None = None, headers: dict | None = None) -> httpx.Response:
    for wait in (1.5, 0):
        reply = httpx.get(
            url, params=params, timeout=10, follow_redirects=True,
            headers={"User-Agent": "StockIntelligencePlatform/0.1"} | (headers or {}),
        )
        if not wait or reply.status_code not in (429, 502, 503):
            break
        time.sleep(wait)
    reply.raise_for_status()
    return reply


def _moment(text: str | None) -> dt.datetime | None:
    if not text:
        return None
    try:
        found = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            found = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return (found if found.tzinfo else found.replace(tzinfo=UTC)).astimezone(UTC)


def parse_feed(body: bytes, *, publisher: str, found_by: str, primary: bool = False) -> list[Story]:
    """Stories from an RSS file. An undated item is dropped: it cannot be placed in time."""
    if len(body) > _MAX_FEED_BYTES or b"<!ENTITY" in body:
        raise ValueError("feed refused: too large, or it defines entities")
    out = []
    for item in ET.fromstring(body.lstrip(b"\xef\xbb\xbf\r\n ")).iter("item"):
        when = _moment(item.findtext("pubDate"))
        title, link = clean(item.findtext("title") or ""), (item.findtext("link") or "").strip()
        if when is None or not title or not link.startswith(("https://", "http://")):
            continue
        who = clean(item.findtext("source") or "") or publisher
        title = title.removesuffix(f" - {who}")
        snippet = clean(item.findtext("description") or "")
        # Google repeats the headline as the description.
        snippet = "" if snippet.startswith(title[:40]) else snippet[:400]
        out.append(Story(title, link, who, when, found_by, snippet, primary))
    return out


def _google(q: Question) -> list[Story]:
    days = max(1, (dt.datetime.now(UTC) - q.since).days)
    out = []
    for search in q.searches:
        reply = _fetch(
            "https://news.google.com/rss/search",
            {"q": f"{search} when:{days}d", "hl": f"en-{q.country}", "gl": q.country,
             "ceid": f"{q.country}:en"},
        )
        out += parse_feed(reply.content, publisher="Google News", found_by="google_news")
    return out


def _yahoo(q: Question) -> list[Story]:
    reply = _fetch(
        "https://feeds.finance.yahoo.com/rss/2.0/headline",
        {"s": q.ticker, "region": "US", "lang": "en-US"},
    )
    return parse_feed(reply.content, publisher="Yahoo Finance", found_by="yahoo")


def _eodhd(q: Question) -> list[Story]:
    provider = get_provider("eodhd")
    assert isinstance(provider, EodhdProvider)
    out = []
    for row in provider.fetch_news(q.eodhd_symbol, q.since.date()):
        when, link = _moment(row.get("date")), str(row.get("link") or "")
        if when and link.startswith("https://"):
            host = link.split("/")[2].removeprefix("www.")
            out.append(
                Story(clean(str(row.get("title"))), link, host, when, "eodhd",
                      clean(str(row.get("content") or ""))[:400])
            )
    return out


def _searxng(q: Question) -> list[Story]:
    base = (settings.web_searxng_url or "").rstrip("/")
    out = []
    for search in q.searches:
        payload = _fetch(
            f"{base}/search",
            {"q": search, "format": "json", "categories": "news", "time_range": "month"},
        ).json()
        for row in payload.get("results") or ():
            when, link = _moment(row.get("publishedDate")), str(row.get("url") or "")
            if when and link.startswith("https://"):
                out.append(
                    Story(clean(str(row.get("title"))), link,
                          link.split("/")[2].removeprefix("www."), when, "searxng",
                          clean(str(row.get("content") or ""))[:400])
                )
    return out


def _brave(q: Question) -> list[Story]:
    out = []
    for search in q.searches:
        payload = _fetch(
            "https://api.search.brave.com/res/v1/news/search",
            {"q": search, "freshness": "pw", "count": 20},
            {"X-Subscription-Token": settings.brave_search_key or ""},
        ).json()
        for row in payload.get("results") or ():
            when, link = _moment(row.get("page_age")), str(row.get("url") or "")
            if when and link.startswith("https://"):
                out.append(
                    Story(clean(str(row.get("title"))), link,
                          link.split("/")[2].removeprefix("www."), when, "brave",
                          clean(str(row.get("description") or ""))[:400])
                )
    return out


BANKS = {
    "fed": ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    "ecb": ("European Central Bank", "https://www.ecb.europa.eu/rss/press.html"),
    "boe": ("Bank of England", "https://www.bankofengland.co.uk/rss/news"),
    "rbi": ("Reserve Bank of India", "https://www.rbi.org.in/pressreleases_rss.xml"),
}


def _bank(code: str) -> Callable[[Question], list[Story]]:
    name, url = BANKS[code]
    return lambda q: parse_feed(_fetch(url).content, publisher=name, found_by=code, primary=True)


def sources_for(q: Question) -> dict[str, Callable[[Question], list[Story]]]:
    """The searches that apply to a question, by the name shown to people."""
    out: dict[str, Callable[[Question], list[Story]]] = {}
    if q.eodhd_symbol and "eodhd" in active_provider_keys():
        out["EODHD news"] = _eodhd
    if settings.web_searxng_url:
        out["SearXNG"] = _searxng
    if settings.brave_search_key:
        out["Brave Search"] = _brave
    if settings.news_feeds_enabled:
        out["Google News"] = _google
        if q.ticker and q.country == "US":
            out["Yahoo Finance"] = _yahoo
    for code in q.central_banks:
        out[BANKS[code][0]] = _bank(code)
    return out


def search(q: Question) -> tuple[list[Story], list[str], list[str]]:
    """Ask every source at once: stories since ``q.since``, who answered, who did not."""
    sources = sources_for(q)
    stories: list[Story] = []
    answered, failed = [], []
    with ThreadPoolExecutor(max(1, len(sources))) as pool:
        jobs = {name: pool.submit(ask, q) for name, ask in sources.items()}
        for name, job in jobs.items():
            try:
                found = job.result()
            except Exception as exc:
                # The type only: an address in the message may carry a key.
                log.warning("news_source_failed", source=name, error=type(exc).__name__)
                failed.append(name)
            else:
                answered.append(name)
                stories += [s for s in found if s.published_at >= q.since]
    return stories, answered, failed
