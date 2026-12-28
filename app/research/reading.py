"""Reading headlines with rules that can be checked.

No language model is involved, so the same headline always gets the same
reading, and how often the reading is right has been measured: see
``TONE_TEST``. What a story is about, how it sounds and which figures it gives
are taken from its own words; nothing is added.
"""

from __future__ import annotations

import datetime as dt
import html
import re
from dataclasses import dataclass, field

from app.db.models.enums import EventCategory


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_POSITIVE = _words("""
beat beats beating bounce bounces boost boosts boosted breakthrough bull bullish buyback climb
climbs climbed exceed exceeds exceeded gain gains gained growth high highs improve improves
improved improvement jump jumps jumped optimism optimistic outperform outperforms outperformed
overweight positive profitable raise raised raises rallies rally rallied rallying rebound
rebounds rebounded record recover recovers recovered recovery rise rises rising rose rocket
rockets soar soars soared solid strong stronger strength surge surges surged surpass surpasses
surpassed top tops topped upbeat upgrade upgraded upgrades upside win wins won approval approved
approves expands expansion accelerates outpaces
""")
_NEGATIVE = _words("""
bear bearish bankruptcy bankrupt collapse collapses collapsed concern concerns crash crashes
crashed crisis cut cuts cutting debt-laden decline declines declined declining delay delays
delayed disappoint disappoints disappointed disappointing downbeat downgrade downgraded
downgrades downside downturn drop drops dropped dropping dump dumping fall falls falling fell
fear fears fraud halt halts halted hurt hurts investigation lawsuit layoff layoffs lose loses
losing loss losses lost low lower lows miss misses missed negative plunge plunges plunged
plummet plummets plummeted pressure probe probes recall recalls recession risk risks sag sags
selloff sell-off shortfall sink sinks sank slash slashes slashed slide slides slid slip slips
slipped slowdown slump slumps slumped struggle struggles struggling sue sued sues suspend
suspends suspended tumble tumbles tumbled underperform underweight warn warning warns warned
weak weaker weakness worries worry worse worst hack hacked exploit defaults default breach ban
bans banned
""")
# Falling costs are good news. These flip the word that acts on them.
_BAD_THINGS = _words("""
cost costs loss losses debt inflation tariff tariffs unemployment expenses deficit fears
worries concerns risk risks rates layoffs
""")
_DOWN = _words("""
cut cuts lower lowers decline declines drop drops fall falls fell falling ease eases easing
slash slashes slashed reduce reduces reduced narrow narrows narrowed shrink shrinks
""")
_UP = _words("""
raise raised raises rise rises rising rose jump jumps surge surges soar soars
""")
_NOT = _words("""
no not never without fails failed isn't doesn't didn't won't wasn't can't hardly
""")

# A share or an index "up 4%", however the sentence around it is worded.
_MOVE = re.compile(
    r"(?:\b(up|down|gains?|adds?|loses?|off)\s+|([+\-\u2212]))(\d+(?:\.\d+)?)\s?%", re.I
)
_WORD = re.compile(r"[a-z][a-z'\-]*")
_LINK = re.compile(r"https?://\S+|\$[A-Za-z.\-]+")
_FIGURE = re.compile(
    r"(?:[$€£₹]|Rs\.?\s?|US\$)\s?\d[\d,]*(?:\.\d+)?\s?"
    r"(?:trillion|billion|million|crore|lakh|tn|bn|mn|[TBMK]\b)?"
    r"|[+\-\u2212]?\d[\d,]*(?:\.\d+)?\s?"
    r"(?:%|percent|per cent|percentage points|basis points|bps\b)",
    re.I,
)

_TOPICS: tuple[tuple[str, re.Pattern], ...] = tuple(
    (topic, re.compile(rf"\b(?:{words})\b", re.I))
    for topic, words in (
        (EventCategory.GUIDANCE,
         r"guidance|forecasts?|outlook|raises? view|profit warning"),
        (EventCategory.EARNINGS,
         r"earnings|results|revenue|profits?|eps|quarter(?:ly)?|q[1-4]|net income|sales rise|"
         r"sales fall"),
        (EventCategory.MERGER_ACQUISITION,
         r"acqui(?:re|res|red|sition)|merger?s?|takeover|buyout|stake in|to buy|spin-?off"),
        (EventCategory.LEGAL,
         r"lawsuits?|sues?|sued|court|judge|settle(?:s|ment)?|fraud|antitrust|fined?"),
        (EventCategory.REGULATORY,
         r"regulators?|sec|fda|sebi|rbi|doj|ftc|cftc|ban(?:s|ned)?|sanctions?|tariffs?|"
         r"export controls?|probe"),
        (EventCategory.LEADERSHIP,
         r"ceo|cfo|chair(?:man|woman)?|resigns?|steps? down|appoint(?:s|ed)?"),
        (EventCategory.ANALYST_ACTION,
         r"upgraded?s?|downgraded?s?|price target|overweight|underweight|initiates?|"
         r"reiterates?|analysts?"),
        (EventCategory.DIVIDEND,
         r"dividends?|buybacks?|repurchases?"),
        (EventCategory.MACRO_RELEASE,
         r"fed|fomc|ecb|inflation|cpi|jobs report|payrolls?|gdp|rate (?:cut|hike|decision)s?|"
         r"interest rates?|opec"),
        (EventCategory.MARKET_STRUCTURE,
         r"etfs?|inflows?|outflows?|liquidat(?:ed|ions?)|hack(?:ed)?|exploit|listing|"
         r"delist(?:ed|ing)?|index inclusion"),
        (EventCategory.PRODUCT,
         r"launch(?:es|ed)?|unveils?|releases?|new product|recalls?|partnership|contract"),
    )
)

# Measured on 2,388 hand-labelled headlines the word lists were not built on
# (Twitter Financial News Sentiment, MIT licence); ``scripts/test_tone.py``.
TONE_TEST: dict[str, float] = {
    "headlines": 2388,
    "right": 0.759,
    "right_if_always_neutral": 0.656,
    "good_is_good": 0.659,
    "bad_is_bad": 0.599,
    "side_right": 0.933,
}


@dataclass
class Story:
    """One headline from one publisher."""

    title: str
    url: str
    publisher: str
    published_at: dt.datetime
    # Which of our searches found it.
    found_by: str
    snippet: str = ""
    # Straight from the company, regulator or central bank it is about.
    primary: bool = False
    relevance: float = 0.0
    tone: float = 0.0
    topic: str = EventCategory.OTHER
    figures: list[str] = field(default_factory=list)


def clean(text: str) -> str:
    """Plain text on one line. Feeds carry markup, and some carry worse."""
    text = html.unescape(re.sub(r"<[^>]*>", " ", html.unescape(text or "")))
    return re.sub(r"[\s\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069]+", " ", text).strip()


def tone(text: str) -> float:
    """-1 (bad news) to 1 (good news); 0 when the words do not say."""
    body = _LINK.sub(" ", text)
    score = 0.0
    for word, sign, size in _MOVE.findall(body):
        down = sign in ("-", "\u2212") or word.lower().startswith(("down", "lose", "off"))
        score += (-1 if down else 1) * (1.5 if float(size) >= 1 else 0.5)
    words = _WORD.findall(_MOVE.sub(" ", body).lower().replace("\u2019", "'"))
    for i, word in enumerate(words):
        near = words[max(0, i - 2) : i] + words[i + 1 : i + 4]
        value = (word in _POSITIVE) - (word in _NEGATIVE)
        if word in _DOWN and _BAD_THINGS & set(near):
            value = 1
        elif word in _UP and _BAD_THINGS & set(near):
            value = -1
        elif word in _BAD_THINGS and (_DOWN | _UP) & set(near):
            value = 0  # Already counted with the word that moved it.
        if value and _NOT & set(words[max(0, i - 3) : i]):
            value = -value
        score += value
    return round(max(-1.0, min(1.0, score / 2)), 2)


def topic_of(text: str) -> str:
    return next((t for t, pattern in _TOPICS if pattern.search(text)), EventCategory.OTHER)


def figures_in(text: str) -> list[str]:
    """Amounts exactly as printed, so each can be found again in the source."""
    return list(dict.fromkeys(m.group().strip() for m in _FIGURE.finditer(text)))[:6]


_FILLER = _words("""
a an and are as at be by for from has have in is it its of on or that the this to was will with
after amid over into says said new stock stocks shares share price market markets today why how
""")


def _key_words(title: str) -> frozenset[str]:
    return frozenset(
        w for w in re.findall(r"[a-z0-9%.]+", title.lower()) if w not in _FILLER and len(w) > 1
    )


def group_stories(stories: list[Story]) -> list[list[Story]]:
    """Put headlines about one event together, the first published leading.

    Two belong together when they share most of their telling words and came out
    within three days. The count of different publishers in a group is what
    "reported by" means.
    """
    groups: list[tuple[frozenset[str], list[Story]]] = []
    for story in sorted(stories, key=lambda s: s.published_at):
        words = _key_words(story.title)
        for known, group in groups:
            shared = len(words & known)
            if (
                shared >= 3
                and shared >= 0.5 * min(len(words), len(known))
                and story.published_at - group[0].published_at <= dt.timedelta(days=3)
            ):
                group.append(story)
                break
        else:
            groups.append((words, [story]))
    return [g for _, g in groups]


def relevance_of(title: str, snippet: str, names: tuple[str, ...]) -> float:
    """1 when the headline names the instrument, 0.5 when only the text below does."""
    def named(text: str) -> bool:
        return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text, re.I) for n in names)

    return 1.0 if named(title) else 0.5 if named(snippet) else 0.0
