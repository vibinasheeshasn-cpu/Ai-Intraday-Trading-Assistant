"""Single-position, next-bar executable backtest with stop/target and transaction cost modelling."""

import numpy as np
import pandas as pd


def run(
    candles: pd.DataFrame,
    signals: pd.Series,
    *,
    initial_capital: float = 100000.0,
    fee_bps: float = 5.0,
    slippage_bps: float = 3.0,
) -> dict:
    required = {"timestamp", "open", "high", "low", "close"}
    if missing := required - set(candles):
        raise ValueError(f"Missing candle columns: {sorted(missing)}")
    frame = candles.reset_index(drop=True)
    cash = initial_capital
    position = None
    trades = []
    equity = []
    for i in range(1, len(frame)):
        bar = frame.iloc[i]
        signal = int(signals.iloc[i - 1])
        if position is None and signal:
            side = 1 if signal > 0 else -1
            entry = float(bar.open * (1 + side * slippage_bps / 10_000))
            stop = entry * (1 - side * 0.005)
            target = entry * (1 + side * 0.01)
            position = {
                "side": side,
                "entry": entry,
                "stop": stop,
                "target": target,
                "opened": bar.timestamp,
            }
        elif position:
            hit_stop = (
                bar.low <= position["stop"]
                if position["side"] == 1
                else bar.high >= position["stop"]
            )
            hit_target = (
                bar.high >= position["target"]
                if position["side"] == 1
                else bar.low <= position["target"]
            )
            if hit_stop or hit_target or signal == -position["side"]:
                exit_price = (
                    position["stop"]
                    if hit_stop
                    else position["target"]
                    if hit_target
                    else float(
                        bar.open * (1 - position["side"] * slippage_bps / 10_000)
                    )
                )
                gross = position["side"] * (exit_price / position["entry"] - 1)
                net = gross - 2 * fee_bps / 10_000
                cash *= 1 + net
                trades.append(
                    {
                        "entry_time": position["opened"],
                        "exit_time": bar.timestamp,
                        "return": net,
                        "holding_minutes": (
                            bar.timestamp - position["opened"]
                        ).total_seconds()
                        / 60,
                    }
                )
                position = None
        mark = position["side"] * (bar.close / position["entry"] - 1) if position else 0
        equity.append(cash * (1 + mark))
    return metrics(pd.DataFrame(trades), initial_capital, equity)


def metrics(
    trades: pd.DataFrame,
    initial_capital: float = 100000.0,
    equity_curve: list[float] | None = None,
) -> dict:
    if trades.empty:
        return {
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "average_return": 0.0,
            "average_holding_time": 0.0,
            "trade_logs": [],
            "equity_curve": equity_curve or [initial_capital],
        }
    returns = trades["return"].astype(float)
    curve = np.array(
        equity_curve or (initial_capital * (1 + returns).cumprod()).tolist()
    )
    drawdown = (curve / np.maximum.accumulate(curve) - 1).min()
    gains = returns[returns > 0].sum()
    losses = -returns[returns < 0].sum()
    return {
        "win_rate": float((returns > 0).mean()),
        "profit_factor": float(gains / losses) if losses else float("inf"),
        "sharpe": float(returns.mean() / returns.std(ddof=0) * np.sqrt(252))
        if returns.std(ddof=0)
        else 0.0,
        "max_drawdown": float(drawdown),
        "average_return": float(returns.mean()),
        "average_holding_time": float(trades["holding_minutes"].mean()),
        "trade_logs": trades.to_dict("records"),
        "equity_curve": curve.tolist(),
    }
