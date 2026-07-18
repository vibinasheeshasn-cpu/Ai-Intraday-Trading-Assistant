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
    bullish = x.close > x.ema20 > x.sma50 and x.macd > x.macd_signal and x.adx >= 18
    bearish = x.close < x.ema20 < x.sma50 and x.macd < x.macd_signal and x.adx >= 18
    action = Action.BUY if bullish else Action.SELL if bearish else Action.WAIT
    direction = 1 if action == Action.BUY else -1
    market = max(-1, min(1, (context.nifty_trend + context.banknifty_trend) / 2))
    structure_score = (
        1
        if structure["break_of_structure"] == "bullish"
        else -1
        if structure["break_of_structure"] == "bearish"
        else 0
    )
    probability = (
        _sigmoid(
            -0.15
            + direction
            * (
                1.25 * (x.rsi - 50) / 50
                + 0.9 * (x.macd - x.macd_signal) / max(x.atr, 0.01)
                + 0.65 * market
                + 0.5 * structure_score
                + 0.4 * sentiment.score
            )
            + 0.25 * min(x.relative_volume, 2)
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
        f"Market structure: {structure['market_structure']}",
        sentiment.explanation,
        risk.reason,
    ]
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
