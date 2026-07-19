from math import exp
from core.models import Action, Recommendation
from risk_management.engine import validate


def _sigmoid(value: float) -> float:
    return 1 / (1 + exp(-value))


def decide(
    symbol,
    df,
    structure,
    context,
    sentiment,
    settings,
    *,
    quote=None,
    account_equity: float = 100000.0,
) -> Recommendation:
    x = df.iloc[-1]
    market = max(-1, min(1, (context.nifty_trend + context.banknifty_trend) / 2))
    moving_average_bullish = x.close > x.ema20 > x.sma50
    moving_average_bearish = x.close < x.ema20 < x.sma50
    rsi_bullish = x.rsi > 55
    rsi_bearish = x.rsi < 45
    macd_bullish = x.macd > x.macd_signal
    macd_bearish = x.macd < x.macd_signal
    vwap_bullish = x.close > x.vwap and x.close > x.anchored_vwap
    vwap_bearish = x.close < x.vwap and x.close < x.anchored_vwap
    volume_profile_bullish = x.close > x.volume_poc
    volume_profile_bearish = x.close < x.volume_poc
    supply_demand_bullish = bool(
        structure["fair_value_gap"] == "bullish"
        or (
            structure["demand_zone"]
            and structure["demand_zone"][0] <= x.close <= structure["demand_zone"][1]
        )
    )
    supply_demand_bearish = bool(
        structure["fair_value_gap"] == "bearish"
        or (
            structure["supply_zone"]
            and structure["supply_zone"][0] <= x.close <= structure["supply_zone"][1]
        )
    )
    structure_score = (
        1
        if structure["break_of_structure"] == "bullish"
        else -1
        if structure["break_of_structure"] == "bearish"
        else 0
    )
    order_flow_score = (
        1
        if structure["order_flow"] == "bullish"
        else -1
        if structure["order_flow"] == "bearish"
        else 0
    )
    liquidity_score = (
        1
        if structure["liquidity_sweep"] and structure["sweep_direction"] == "low"
        else -1
        if structure["liquidity_sweep"] and structure["sweep_direction"] == "high"
        else 0
    )
    fibonacci_score = 1 if structure["fib_level"] else 0
    bullish = (
        moving_average_bullish
        and rsi_bullish
        and macd_bullish
        and x.adx >= 18
        and (
            structure_score >= 0
            or order_flow_score >= 0
            or supply_demand_bullish
            or vwap_bullish
            or volume_profile_bullish
        )
    )
    bearish = (
        moving_average_bearish
        and rsi_bearish
        and macd_bearish
        and x.adx >= 18
        and (
            structure_score <= 0
            or order_flow_score <= 0
            or supply_demand_bearish
            or vwap_bearish
            or volume_profile_bearish
        )
    )
    action = Action.BUY if bullish else Action.SELL if bearish else Action.WAIT
    direction = 1 if action == Action.BUY else -1
    probability = (
        _sigmoid(
            -0.15
            + direction
            * (
                1.15 * (x.rsi - 50) / 50
                + 0.9 * (x.macd - x.macd_signal) / max(x.atr, 0.01)
                + 0.65 * market
                + 0.55 * structure_score
                + 0.45 * order_flow_score
                + 0.35 * liquidity_score
                + 0.35 * (1 if fibonacci_score else 0)
                + 0.3 * (1 if supply_demand_bullish else -1 if supply_demand_bearish else 0)
                + 0.25 * (1 if vwap_bullish else -1 if vwap_bearish else 0)
                + 0.25 * (1 if volume_profile_bullish else -1 if volume_profile_bearish else 0)
                + 0.25 * (1 if moving_average_bullish else -1 if moving_average_bearish else 0)
                + 0.4 * sentiment.score
            )
            + 0.3 * min(x.relative_volume, 2)
        )
        if action != Action.WAIT
        else 0.5
    )
    entry = float(quote.last_price if quote else x.close)
    atr = float(x.atr)
    stop = entry - direction * max(1.2 * atr, entry * 0.002)
    target = entry + direction * max(2.4 * atr, entry * 0.004)
    risk = validate(
        action,
        entry,
        stop,
        target,
        probability,
        float(x.relative_volume),
        atr / entry,
        settings,
        spread_bps=quote.spread_bps if quote else None,
        account_equity=account_equity,
    )
    reasons = [
        f"ADX {x.adx:.1f}",
        f"RSI {x.rsi:.1f}",
        f"Relative volume {x.relative_volume:.2f}x",
        f"Trend bias: {'bullish' if moving_average_bullish else 'bearish' if moving_average_bearish else 'neutral'}",
        f"VWAP/Anchored VWAP: {'bullish' if vwap_bullish else 'bearish' if vwap_bearish else 'neutral'}",
        f"Volume profile: {'bullish' if volume_profile_bullish else 'bearish' if volume_profile_bearish else 'neutral'}",
        f"Market structure: {structure['market_structure']}",
        f"Order flow: {structure['order_flow'].title()}",
        f"Supply/Demand: {structure['fair_value_gap'] or 'zone-based'}",
        sentiment.explanation,
        risk.reason,
    ]
    if structure["fib_level"]:
        reasons.append(f"Near Fibonacci retracement level {structure['fib_level']}")
    if structure["fair_value_gap"]:
        reasons.append(f"{structure['fair_value_gap'].title()} fair value gap")
    if not risk.approved:
        action = Action.WAIT
        entry = stop = target = None
    return Recommendation(
        symbol=symbol,
        action=action,
        probability=float(probability),
        entry=entry,
        stop_loss=stop,
        target=target,
        quantity=risk.quantity or None,
        score=float(probability * risk.risk_reward if risk.approved else 0),
        reasons=reasons,
    )
