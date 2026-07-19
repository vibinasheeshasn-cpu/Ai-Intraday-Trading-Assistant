"""Causal Smart Money Concepts detectors; signals are features, not trading guarantees."""

import pandas as pd


def _swings(df: pd.DataFrame, window: int = 3) -> tuple[list[int], list[int]]:
    highs, lows = [], []
    for i in range(window, len(df) - window):
        if df.high.iloc[i] == df.high.iloc[i - window : i + window + 1].max():
            highs.append(i)
        if df.low.iloc[i] == df.low.iloc[i - window : i + window + 1].min():
            lows.append(i)
    return highs, lows


def detect(df: pd.DataFrame) -> dict:
    if len(df) < 10:
        raise ValueError("At least 10 candles are required for structure detection")
    last, prior = df.iloc[-1], df.iloc[:-1]
    highs, lows = _swings(df)
    last_high = (
        float(df.high.iloc[highs[-1]]) if highs else float(prior.high.tail(20).max())
    )
    last_low = float(df.low.iloc[lows[-1]]) if lows else float(prior.low.tail(20).min())
    bullish_bos, bearish_bos = last.close > last_high, last.close < last_low
    trend_up = (
        len(highs) > 1
        and len(lows) > 1
        and df.high.iloc[highs[-1]] > df.high.iloc[highs[-2]]
        and df.low.iloc[lows[-1]] > df.low.iloc[lows[-2]]
    )
    choch = (trend_up and bearish_bos) or (not trend_up and bullish_bos)
    body = abs(last.close - last.open)
    gap_up = bool(last.low > df.high.iloc[-3]) if len(df) >= 3 else False
    gap_down = bool(last.high < df.low.iloc[-3]) if len(df) >= 3 else False
    sweep_high = bool(last.high > last_high and last.close < last_high)
    sweep_low = bool(last.low < last_low and last.close > last_low)
    # Latest opposing candle before displacement; its range is the order-block zone.
    displacement = prior.tail(8)
    bull_candidates = displacement[displacement.close < displacement.open]
    bear_candidates = displacement[displacement.close > displacement.open]
    bull_ob = bull_candidates.iloc[-1] if not bull_candidates.empty else prior.iloc[-1]
    bear_ob = bear_candidates.iloc[-1] if not bear_candidates.empty else prior.iloc[-1]
    pivot_high, pivot_low = (
        float(prior.high.tail(50).max()),
        float(prior.low.tail(50).min()),
    )
    midpoint = (pivot_high + pivot_low) / 2

    # Fibonacci Retracement Levels
    diff = pivot_high - pivot_low
    closest_level = None
    closest_dist = float("inf")
    levels = [0.236, 0.382, 0.500, 0.618, 0.786]
    for lvl in levels:
        val = pivot_high - lvl * diff
        dist = abs(last.close - val) / last.close
        if dist < closest_dist:
            closest_dist = dist
            closest_level = (lvl, val)
    fib_label = f"{closest_level[0]*100:.1f}%" if closest_dist < 0.01 else None

    # Order flow approximation (volume imbalance of recent candles)
    recent = df.tail(10)
    buying_vol = recent[recent.close >= recent.open].volume.sum()
    selling_vol = recent[recent.close < recent.open].volume.sum()
    total_vol = buying_vol + selling_vol
    order_flow_ratio = (buying_vol - selling_vol) / max(1.0, total_vol)
    order_flow = "bullish" if order_flow_ratio > 0.15 else "bearish" if order_flow_ratio < -0.15 else "neutral"

    return {
        "breakout": bullish_bos,
        "breakdown": bearish_bos,
        "support": last_low,
        "resistance": last_high,
        "break_of_structure": "bullish"
        if bullish_bos
        else "bearish"
        if bearish_bos
        else None,
        "change_of_character": choch,
        "liquidity_sweep": sweep_high or sweep_low,
        "sweep_direction": "high" if sweep_high else "low" if sweep_low else None,
        "fair_value_gap": "bullish"
        if gap_up and body > last.atr * 0.5
        else "bearish"
        if gap_down and body > last.atr * 0.5
        else None,
        "bullish_order_block": (float(bull_ob.low), float(bull_ob.high)),
        "bearish_order_block": (float(bear_ob.low), float(bear_ob.high)),
        "demand_zone": (float(bull_ob.low), float(bull_ob.high)),
        "supply_zone": (float(bear_ob.low), float(bear_ob.high)),
        "premium_discount": "discount" if last.close < midpoint else "premium",
        "market_structure": "up" if trend_up else "down",
        "fib_level": fib_level if (fib_level := fib_label) else None,
        "order_flow": order_flow,
    }
