"""Market-data adapters. Adapters normalise vendor payloads at the boundary."""

from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
import hashlib
from typing import Any
import httpx
import numpy as np
from core.models import Candle, MarketContext, Quote

TIMEFRAME_TO_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "1d": 1440}


class MarketDataProvider(ABC):
    @abstractmethod
    def universe(self, limit: int) -> list[str]:
        raise RuntimeError("Provider must implement universe")

    @abstractmethod
    def candles(self, symbol: str, timeframe: str, limit: int = 250) -> list[Candle]:
        raise RuntimeError("Provider must implement candles")

    @abstractmethod
    def quote(self, symbol: str) -> Quote:
        raise RuntimeError("Provider must implement quote")

    @abstractmethod
    def context(self) -> MarketContext:
        raise RuntimeError("Provider must implement context")


class UpstoxProvider(MarketDataProvider):
    """Upstox v2 adapter. Requires a valid OAuth access token and instrument keys."""

    def __init__(
        self,
        access_token: str,
        base_url: str = "https://api.upstox.com/v2/",
        universe_symbols: str = "",
    ):
        if not access_token:
            raise ValueError(
                "UPSTOX_ACCESS_TOKEN is required when DATA_PROVIDER=upstox"
            )
        self.client = httpx.Client(
            base_url=base_url,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
            },
            timeout=15,
        )
        self.universe_symbols = tuple(
            symbol.strip() for symbol in universe_symbols.split(",") if symbol.strip()
        )

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        response = self.client.get(path, params=params)
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Upstox request failed: {payload}")
        return payload["data"]

    def universe(self, limit: int) -> list[str]:
        if not self.universe_symbols:
            raise ValueError(
                "UNIVERSE_SYMBOLS is required for Upstox scans; supply approved liquid instrument keys separated by commas"
            )
        return list(self.universe_symbols[:limit])

    def candles(self, symbol: str, timeframe: str, limit: int = 250) -> list[Candle]:
        if timeframe not in TIMEFRAME_TO_MINUTES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        now = datetime.now(UTC).date()
        start = now - timedelta(days=max(5, limit // 60 + 5))
        data = self._get(f"historical-candle/{symbol}/{timeframe}/{now}/{start}")
        rows = data.get("candles", [])[-limit:]
        return [
            Candle(
                timestamp=datetime.fromisoformat(r[0].replace("Z", "+00:00")),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]),
            )
            for r in rows
        ]

    def quote(self, symbol: str) -> Quote:
        row = self._get("market-quote/quotes", {"instrument_key": symbol})[symbol]
        return Quote(
            symbol=symbol,
            last_price=float(row["last_price"]),
            bid=row.get("depth", {}).get("buy", [{}])[0].get("price"),
            ask=row.get("depth", {}).get("sell", [{}])[0].get("price"),
            timestamp=datetime.now(UTC),
        )

    def context(self) -> MarketContext:
        # Context may be sourced from configured benchmark instrument keys by caller/provider extension.
        return MarketContext()


class SyntheticProvider(MarketDataProvider):
    """Deterministic test/development feed; never use for investment decisions."""

    def universe(self, limit: int) -> list[str]:
        return [f"NSE:STOCK{i:04d}" for i in range(1, limit + 1)]

    def candles(self, symbol: str, timeframe: str, limit: int = 250) -> list[Candle]:
        minutes = TIMEFRAME_TO_MINUTES.get(timeframe)
        if minutes is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        seed = int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:4], "big")
        rng = np.random.default_rng(seed)
        returns = rng.normal(0.00015, 0.004, limit)
        close = 100 * np.exp(np.cumsum(returns))
        now = datetime.now(UTC)
        candles = []
        for i, price in enumerate(close):
            opening = float(close[i - 1] if i else price)
            closing = float(price)
            wick = abs(float(returns[i])) * price + 0.001
            candles.append(
                Candle(
                    timestamp=now - timedelta(minutes=minutes * (limit - i)),
                    open=opening,
                    high=max(opening, closing) + wick,
                    low=max(0.01, min(opening, closing) - wick),
                    close=closing,
                    volume=float(rng.integers(5_000, 100_000)),
                )
            )
        return candles

    def quote(self, symbol: str) -> Quote:
        last = self.candles(symbol, "1m", 1)[-1].close
        return Quote(
            symbol=symbol,
            last_price=last,
            bid=last * 0.9998,
            ask=last * 1.0002,
            timestamp=datetime.now(UTC),
        )

    def context(self) -> MarketContext:
        return MarketContext(
            nifty_trend=0.3, banknifty_trend=0.2, vix=14, advance_decline=1.25
        )


class YahooFinanceProvider(MarketDataProvider):
    """Yahoo Finance adapter. Totally free, no access tokens required."""

    def __init__(self, universe_symbols: str = ""):
        self.client = httpx.Client(
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15
        )
        if universe_symbols:
            self.universe_symbols = [
                sym.strip() for sym in universe_symbols.split(",") if sym.strip()
            ]
        else:
            self.universe_symbols = [
                "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
                "SBIN.NS", "BHARTIARTL.NS", "LT.NS", "ITC.NS", "HINDUNILVR.NS"
            ]

    def universe(self, limit: int) -> list[str]:
        return self.universe_symbols[:limit]

    def candles(self, symbol: str, timeframe: str, limit: int = 250) -> list[Candle]:
        if timeframe not in TIMEFRAME_TO_MINUTES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        
        interval = timeframe
        range_str = "5d"
        if limit <= 75 and interval in ("1m", "5m"):
            range_str = "1d"
        elif limit > 375:
            range_str = "1mo"
        elif limit > 75:
            range_str = "5d"
            
        clean_symbol = symbol.strip()
        if not clean_symbol.endswith(".NS") and not clean_symbol.endswith(".BO") and ":" not in clean_symbol:
            clean_symbol = f"{clean_symbol}.NS"
        elif ":" in clean_symbol:
            parts = clean_symbol.split(":")
            clean_symbol = f"{parts[1]}.NS"

        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{clean_symbol}"
        params = {"interval": interval, "range": range_str}
        response = self.client.get(url, params=params)
        response.raise_for_status()
        res_data = response.json()
        
        if not res_data.get("chart", {}).get("result"):
            raise ValueError(f"No data returned for symbol {symbol}")
            
        chart_result = res_data["chart"]["result"][0]
        timestamps = chart_result.get("timestamp", [])
        quote = chart_result.get("indicators", {}).get("quote", [{}])[0]
        
        opens = quote.get("open", [])
        highs = quote.get("high", [])
        lows = quote.get("low", [])
        closes = quote.get("close", [])
        volumes = quote.get("volume", [])
        
        candles = []
        for i in range(len(timestamps)):
            if (opens[i] is None or highs[i] is None or 
                lows[i] is None or closes[i] is None):
                continue
                
            open_val = float(opens[i])
            high_val = float(highs[i])
            low_val = float(lows[i])
            close_val = float(closes[i])
            high_val = max(high_val, open_val, close_val)
            low_val = min(low_val, open_val, close_val)
            
            candles.append(
                Candle(
                    timestamp=datetime.fromtimestamp(timestamps[i], UTC),
                    open=open_val,
                    high=high_val,
                    low=low_val,
                    close=close_val,
                    volume=float(volumes[i] or 0),
                )
            )
        return candles[-limit:]

    def quote(self, symbol: str) -> Quote:
        clean_symbol = symbol.strip()
        if not clean_symbol.endswith(".NS") and not clean_symbol.endswith(".BO") and ":" not in clean_symbol:
            clean_symbol = f"{clean_symbol}.NS"
        elif ":" in clean_symbol:
            parts = clean_symbol.split(":")
            clean_symbol = f"{parts[1]}.NS"

        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{clean_symbol}"
        params = {"interval": "1m", "range": "1d"}
        response = self.client.get(url, params=params)
        response.raise_for_status()
        res_data = response.json()
        
        if not res_data.get("chart", {}).get("result"):
            raise ValueError(f"No quote data returned for symbol {symbol}")
            
        meta = res_data["chart"]["result"][0]["meta"]
        last_price = float(meta.get("regularMarketPrice") or 0)
        
        if last_price == 0:
            candles = self.candles(symbol, "1m", 1)
            if candles:
                last_price = candles[-1].close
                
        return Quote(
            symbol=symbol,
            last_price=last_price,
            bid=last_price * 0.9998,
            ask=last_price * 1.0002,
            timestamp=datetime.now(UTC),
        )

    def context(self) -> MarketContext:
        try:
            nifty = self.candles("^NSEI", "5m", 2)
            if len(nifty) >= 2:
                nifty_trend = (nifty[-1].close - nifty[-2].close) / nifty[-2].close * 100
            else:
                nifty_trend = 0.0
        except Exception:
            nifty_trend = 0.0
            
        return MarketContext(
            nifty_trend=nifty_trend,
            banknifty_trend=0.0,
            vix=15.0,
            advance_decline=1.0
        )


def get_provider(
    name: str = "synthetic",
    *,
    access_token: str = "",
    base_url: str = "https://api.upstox.com/v2/",
    universe_symbols: str = "",
) -> MarketDataProvider:
    if name == "synthetic":
        return SyntheticProvider()
    if name == "upstox":
        return UpstoxProvider(access_token, base_url, universe_symbols)
    if name == "yfinance":
        return YahooFinanceProvider(universe_symbols)
    raise ValueError(
        f"Unknown DATA_PROVIDER '{name}'. Supported providers: synthetic, upstox, yfinance"
    )
