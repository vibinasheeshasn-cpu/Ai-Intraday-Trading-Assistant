from dataclasses import dataclass
from core.models import Action


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str
    risk_reward: float
    quantity: int


def validate(
    action,
    entry,
    stop,
    target,
    probability,
    relative_volume,
    atr_pct,
    settings,
    *,
    spread_bps: float | None = None,
    account_equity: float = 100000.0,
) -> RiskDecision:
    if action == Action.WAIT:
        return RiskDecision(False, "No directional setup", 0, 0)
    risk = abs(entry - stop)
    reward = abs(target - entry)
    rr = reward / risk if risk > 0 else 0
    if risk == 0:
        return RiskDecision(False, "Invalid stop distance", rr, 0)
    checks = [
        (probability >= settings.min_confidence, "Low confidence"),
        (rr >= settings.min_risk_reward, "Poor risk/reward"),
        (relative_volume >= settings.min_relative_volume, "Low volume"),
        (atr_pct <= settings.max_atr_pct, "High volatility"),
        (spread_bps is None or spread_bps <= settings.max_spread_bps, "Large spread"),
    ]
    failed = next((reason for accepted, reason in checks if not accepted), None)
    quantity = max(1, int((account_equity * settings.risk_per_trade_pct) / risk))
    return RiskDecision(
        failed is None,
        failed or "Risk gates passed",
        rr,
        quantity if failed is None else 0,
    )
