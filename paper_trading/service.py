from datetime import UTC, datetime
from core.models import Action, PaperOrder


class PaperBroker:
    """Thread-safe-enough process-local simulator with deterministic realised P&L accounting."""

    def __init__(self):
        self._trades = []
        self._id = 0

    def place(self, order: PaperOrder):
        if order.side not in (Action.BUY, Action.SELL):
            raise ValueError("Paper orders must be BUY or SELL")
        self._id += 1
        trade = {
            "id": self._id,
            **order.model_dump(mode="json"),
            "status": "OPEN",
            "opened_at": datetime.now(UTC).isoformat(),
            "exit_price": None,
            "realized_pnl": None,
        }
        self._trades.append(trade)
        return trade

    def close(self, trade_id: int, exit_price: float):
        if exit_price <= 0:
            raise ValueError("exit_price must be positive")
        trade = next((item for item in self._trades if item["id"] == trade_id), None)
        if trade is None:
            raise KeyError(trade_id)
        if trade["status"] != "OPEN":
            raise ValueError("Trade is already closed")
        sign = 1 if trade["side"] == Action.BUY else -1
        trade.update(
            status="CLOSED",
            exit_price=exit_price,
            closed_at=datetime.now(UTC).isoformat(),
            realized_pnl=sign * (exit_price - trade["entry_price"]) * trade["quantity"],
        )
        return trade

    def trades(self):
        return list(self._trades)


broker = PaperBroker()
