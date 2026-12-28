"""What the code has to know about coins by name, in one place."""

from __future__ import annotations

import re

# Tickers people mean as coins, and what a headline calls them.
COIN_NAMES = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "XRP": "XRP", "DOGE": "Dogecoin",
    "BNB": "BNB", "ADA": "Cardano", "AVAX": "Avalanche", "LINK": "Chainlink", "DOT": "Polkadot",
    "LTC": "Litecoin", "TRX": "Tron", "SHIB": "Shiba Inu", "PEPE": "Pepe coin",
    "HYPE": "Hyperliquid", "GRAM": "Gram crypto", "SUI": "Sui crypto", "XLM": "Stellar",
    "HBAR": "Hedera", "BCH": "Bitcoin Cash", "UNI": "Uniswap", "NEAR": "Near Protocol",
    "APT": "Aptos", "ICP": "Internet Computer", "ETC": "Ethereum Classic", "XMR": "Monero",
    "ZEC": "Zcash", "ATOM": "Cosmos crypto", "FIL": "Filecoin", "ARB": "Arbitrum",
    "OP": "Optimism crypto", "POL": "Polygon crypto", "AAVE": "Aave", "TAO": "Bittensor",
    "BONK": "Bonk", "WIF": "dogwifhat", "FLOKI": "Floki", "ONDO": "Ondo Finance",
    "ENA": "Ethena", "WLD": "Worldcoin", "ALGO": "Algorand", "VET": "VeChain",
    "USDT": "Tether", "USDC": "USDC stablecoin", "DAI": "Dai stablecoin",
}

# Coins that changed their ticker, each old one for one new one. The old ticker
# may since belong to another coin, so it must not simply be looked up.
RENAMED = {"TON": "GRAM", "MATIC": "POL", "RNDR": "RENDER", "FTM": "S", "EOS": "A"}

# Listed companies or funds share these tickers, so the answer says which was meant.
ALSO_LISTED = frozenset({
    "APT", "ARB", "ATOM", "BCH", "BTC", "ETC", "ETH", "ICP", "LINK", "LTC", "NEAR", "OP", "SOL",
    "SUI", "TRX", "UNI", "XRP",
})

# Coins an issuer holds at one dollar.
STABLECOINS = frozenset({
    "USDT", "USDC", "DAI", "FDUSD", "PYUSD", "USDE", "USDS", "TUSD", "RLUSD", "USD1", "USDP",
    "GUSD", "FRAX",
})


def coin_of(symbol: str) -> str:
    return symbol.upper().removesuffix("-USD")


def same_coin(ticker: str, name: str) -> bool:
    """Whether a source's coin is the known one, not a namesake with its ticker."""
    known = COIN_NAMES.get(ticker.upper())
    if known is None:
        return True
    generic = {"coin", "crypto", "stablecoin", "protocol", "finance"}
    words = [set(re.findall(r"[a-z0-9]+", n.lower())) - generic for n in (known, name)]
    return bool(words[0] & words[1])


def is_stablecoin(symbol: str) -> bool:
    return coin_of(symbol) in STABLECOINS
