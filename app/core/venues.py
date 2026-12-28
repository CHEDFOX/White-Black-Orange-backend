"""The world's exchanges: how a symbol names one, and what its prices are quoted in.

A share outside the US is written with its exchange: ``RELIANCE.NS``, ``7203.T``,
``HSBA.L``. The suffixes are Yahoo's, because that is the free source that has
them; the usual names (``.NSE``, ``NSE:RELIANCE``) are understood too.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Venue:
    suffix: str
    place: str
    # EODHD's code for the same exchange. It does not list India's.
    eodhd: str


_VENUES = (
    # Asia and the Pacific
    ("NS", "National Stock Exchange of India", "NSE"),
    ("BO", "BSE, India", "BSE"),
    ("T", "Tokyo", "TSE"),
    ("SS", "Shanghai", "SHG"),
    ("SZ", "Shenzhen", "SHE"),
    ("HK", "Hong Kong", "HK"),
    ("TW", "Taiwan", "TW"),
    ("TWO", "Taipei Exchange", "TWO"),
    ("KS", "Korea", "KO"),
    ("KQ", "KOSDAQ, Korea", "KQ"),
    ("SI", "Singapore", "SG"),
    ("KL", "Malaysia", "KLSE"),
    ("JK", "Indonesia", "JK"),
    ("BK", "Thailand", "BK"),
    ("VN", "Vietnam", "VN"),
    ("AX", "Australia", "AU"),
    ("NZ", "New Zealand", "NZ"),
    # Europe
    ("L", "London", "LSE"),
    ("IR", "Dublin", "IR"),
    ("DE", "Xetra, Germany", "XETRA"),
    ("F", "Frankfurt", "F"),
    ("PA", "Paris", "PA"),
    ("AS", "Amsterdam", "AS"),
    ("BR", "Brussels", "BR"),
    ("LS", "Lisbon", "LS"),
    ("MC", "Madrid", "MC"),
    ("MI", "Milan", "MI"),
    ("SW", "Switzerland", "SW"),
    ("VI", "Vienna", "VI"),
    ("ST", "Stockholm", "ST"),
    ("OL", "Oslo", "OL"),
    ("CO", "Copenhagen", "CO"),
    ("HE", "Helsinki", "HE"),
    ("IC", "Iceland", "IC"),
    ("TL", "Tallinn", "TL"),
    ("AT", "Athens", "AT"),
    ("WA", "Warsaw", "WAR"),
    ("PR", "Prague", "PR"),
    ("BD", "Budapest", "BUD"),
    ("RO", "Bucharest", "RO"),
    ("IS", "Istanbul", "IS"),
    # The Americas
    ("TO", "Toronto", "TO"),
    ("V", "TSX Venture, Canada", "V"),
    ("NE", "Cboe Canada", "NEO"),
    ("MX", "Mexico", "MX"),
    ("SA", "B3, Brazil", "SA"),
    ("BA", "Buenos Aires", "BA"),
    ("SN", "Santiago", "SN"),
    ("CL", "Colombia", "CL"),
    # The Middle East and Africa
    ("SR", "Saudi Arabia", "SR"),
    ("QA", "Qatar", "QA"),
    ("AE", "Dubai", "AE"),
    ("KW", "Kuwait", "KW"),
    ("TA", "Tel Aviv", "TA"),
    ("JO", "Johannesburg", "JSE"),
)
VENUES: dict[str, Venue] = {}
for _suffix, _place, _eodhd in _VENUES:
    VENUES[_suffix] = Venue(_suffix, _place, _eodhd)
for _venue in list(VENUES.values()):
    VENUES.setdefault(_venue.eodhd, _venue)
VENUES |= {"BOM": VENUES["BO"], "NSI": VENUES["NS"], "LON": VENUES["L"], "TYO": VENUES["T"]}

# Prices quoted in a hundredth or a thousandth of the currency. A London share
# at 1230.6 costs 12.306 pounds, and reading it as pounds is wrong by a hundred.
MINOR_UNITS: dict[str, tuple[str, int]] = {
    "GBp": ("GBP", 2),
    "GBX": ("GBP", 2),
    "ZAc": ("ZAR", 2),
    "ILA": ("ILS", 2),
    "USX": ("USD", 2),
    "KWF": ("KWD", 3),
}

# What people call an index, and its ticker.
INDEX_NAMES: dict[str, str] = {
    "NIFTY": "NSEI", "NIFTY50": "NSEI", "BANKNIFTY": "NSEBANK", "NIFTYIT": "CNXIT",
    "SENSEX": "BSESN", "SP500": "SPX", "GSPC": "SPX", "NASDAQ100": "NDX",
    "NASDAQCOMP": "IXIC", "DOWJONES": "DJI", "FTSE100": "FTSE", "DAX40": "GDAXI",
    "CAC40": "FCHI", "STOXX50": "STOXX50E", "NIKKEI": "N225", "NIKKEI225": "N225",
    "HANGSENG": "HSI", "KOSPI": "KS11", "ASX200": "AXJO", "BOVESPA": "BVSP",
    "SHANGHAI": "000001.SS", "DXY": "DX-Y.NYB",
}
INDEX_CODES = frozenset(INDEX_NAMES.values()) | {"INDIAVIX", "TNX", "TYX", "VXN"}

# The free price of a commodity: the nearest futures contract that trades most.
FUTURES: dict[str, tuple[str, str]] = {
    "XAUUSD": ("GC=F", "Gold, COMEX futures, dollars an ounce"),
    "XAGUSD": ("SI=F", "Silver, COMEX futures, dollars an ounce"),
    "WTI": ("CL=F", "WTI crude oil, NYMEX futures, dollars a barrel"),
    "BRENT": ("BZ=F", "Brent crude oil, NYMEX futures, dollars a barrel"),
    "NATGAS": ("NG=F", "Natural gas, NYMEX futures, dollars per million Btu"),
    "PLATINUM": ("PL=F", "Platinum futures, dollars an ounce"),
    "PALLADIUM": ("PA=F", "Palladium futures, dollars an ounce"),
    "COPPER": ("HG=F", "Copper, COMEX futures, dollars a pound"),
    "ALUMINIUM": ("ALI=F", "Aluminium, COMEX futures, dollars a tonne"),
    "GASOLINE": ("RB=F", "Gasoline futures, dollars a gallon"),
    "HEATINGOIL": ("HO=F", "Heating oil futures, dollars a gallon"),
    "WHEAT": ("ZW=F", "Wheat, CBOT futures, dollars a bushel"),
    "CORN": ("ZC=F", "Corn, CBOT futures, dollars a bushel"),
    "SOYBEAN": ("ZS=F", "Soybeans, CBOT futures, dollars a bushel"),
    "SOYOIL": ("ZL=F", "Soybean oil futures, dollars a pound"),
    "COFFEE": ("KC=F", "Coffee, ICE futures, dollars a pound"),
    "SUGAR": ("SB=F", "Sugar, ICE futures, dollars a pound"),
    "COTTON": ("CT=F", "Cotton, ICE futures, dollars a pound"),
    "COCOA": ("CC=F", "Cocoa, ICE futures, dollars a tonne"),
    "CATTLE": ("LE=F", "Live cattle futures, dollars a pound"),
}
FUTURES_NAMES: dict[str, str] = {ticker: name for name, (ticker, _) in FUTURES.items()}

COMMODITY_NAMES: dict[str, str] = {
    "GOLD": "XAUUSD", "SILVER": "XAGUSD", "OIL": "BRENT", "CRUDE": "WTI", "CRUDEOIL": "WTI",
    "GAS": "NATGAS", "NATURALGAS": "NATGAS", "ALUMINUM": "ALUMINIUM", "SOYBEANS": "SOYBEAN",
    "XPTUSD": "PLATINUM", "XPDUSD": "PALLADIUM",
}

# What an MCX contract follows. Zinc, lead, nickel, mentha oil and the rest have
# no free world price that is still published.
MCX_WORLD: dict[str, str] = {
    **dict.fromkeys(("GOLD", "GOLDM", "GOLDGUINEA", "GOLDPETAL", "GOLDTEN"), "XAUUSD"),
    **dict.fromkeys(("SILVER", "SILVERM", "SILVERMIC", "SILVER100"), "XAGUSD"),
    **dict.fromkeys(("CRUDEOIL", "CRUDEOILM"), "WTI"),
    **dict.fromkeys(("NATURALGAS", "NATGASMINI", "NATGASLITE"), "NATGAS"),
    **dict.fromkeys(("ALUMINIUM", "ALUMINI"), "ALUMINIUM"),
    "COPPER": "COPPER",
    "COTTON": "COTTON",
}
