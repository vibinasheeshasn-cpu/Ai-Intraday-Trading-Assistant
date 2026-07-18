"""Vectorised indicator and market-profile calculations with no forward-looking values."""

import numpy as np
import pandas as pd


def anchored_vwap(frame: pd.DataFrame, anchor_index: int = 0) -> pd.Series:
    sample = frame.iloc[anchor_index:]
    typical = (sample.high + sample.low + sample.close) / 3
    return (typical * sample.volume).cumsum() / sample.volume.cumsum().replace(
        0, np.nan
    )


def volume_profile(frame: pd.DataFrame, bins: int = 24) -> dict[str, float]:
    prices = (frame.high + frame.low + frame.close) / 3
    if prices.empty or prices.max() == prices.min():
        return {
            "poc": float(prices.iloc[-1]),
            "value_area_low": float(prices.iloc[-1]),
            "value_area_high": float(prices.iloc[-1]),
        }
    edges = np.linspace(prices.min(), prices.max(), bins + 1)
    allocated = np.histogram(prices, bins=edges, weights=frame.volume)[0]
    poc = int(allocated.argmax())
    order = np.argsort(allocated)[::-1]
    selected = []
    total = allocated.sum()
    for idx in order:
        selected.append(idx)
        if allocated[selected].sum() >= 0.7 * total:
            break
    return {
        "poc": float((edges[poc] + edges[poc + 1]) / 2),
        "value_area_low": float(edges[min(selected)]),
        "value_area_high": float(edges[max(selected) + 1]),
    }


def features(candles) -> pd.DataFrame:
    frame = (
        pd.DataFrame([c.model_dump() for c in candles])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    close, volume = frame.close, frame.volume
    frame["ema20"] = close.ewm(span=20, adjust=False).mean()
    frame["ema50"] = close.ewm(span=50, adjust=False).mean()
    frame["sma50"] = close.rolling(50, min_periods=1).mean()
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    frame["rsi"] = 100 - 100 / (1 + up / down.replace(0, np.nan))
    frame["macd"] = (
        close.ewm(span=12, adjust=False).mean()
        - close.ewm(span=26, adjust=False).mean()
    )
    frame["macd_signal"] = frame.macd.ewm(span=9, adjust=False).mean()
    prev = close.shift()
    tr = pd.concat(
        [frame.high - frame.low, (frame.high - prev).abs(), (frame.low - prev).abs()],
        axis=1,
    ).max(axis=1)
    frame["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    frame["vwap"] = (
        ((frame.high + frame.low + close) / 3) * volume
    ).cumsum() / volume.cumsum().replace(0, np.nan)
    frame["anchored_vwap"] = anchored_vwap(frame)
    frame["relative_volume"] = volume / volume.rolling(20, min_periods=5).mean()
    frame["obv"] = (np.sign(diff.fillna(0)) * volume).cumsum()
    money_flow = (
        (2 * close - frame.high - frame.low)
        / (frame.high - frame.low).replace(0, np.nan)
        * volume
    ).fillna(0)
    frame["cmf"] = (
        money_flow.rolling(20, min_periods=5).sum()
        / volume.rolling(20, min_periods=5).sum()
    )
    frame["bb_mid"] = close.rolling(20, min_periods=1).mean()
    deviation = close.rolling(20, min_periods=2).std().fillna(0)
    frame["bb_upper"] = frame.bb_mid + 2 * deviation
    frame["bb_lower"] = frame.bb_mid - 2 * deviation
    frame["stoch_rsi"] = (frame.rsi - frame.rsi.rolling(14, min_periods=1).min()) / (
        frame.rsi.rolling(14, min_periods=1).max()
        - frame.rsi.rolling(14, min_periods=1).min()
    ).replace(0, np.nan)
    plus_dm = frame.high.diff().clip(lower=0)
    minus_dm = (-frame.low.diff()).clip(lower=0)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / frame.atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / frame.atr
    frame["adx"] = (
        (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
        .ewm(alpha=1 / 14, adjust=False)
        .mean()
    )
    profile = volume_profile(frame)
    frame["volume_poc"] = profile["poc"]
    frame["value_area_low"] = profile["value_area_low"]
    frame["value_area_high"] = profile["value_area_high"]
    return frame.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
