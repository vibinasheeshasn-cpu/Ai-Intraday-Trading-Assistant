from datetime import UTC, datetime
from enum import StrEnum
from pydantic import BaseModel, Field, model_validator


class Action(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    WAIT = "WAIT"


class Candle(BaseModel):
    timestamp: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)

    @model_validator(mode="after")
    def ohlc_is_valid(self):
        if self.high < max(self.open, self.close, self.low) or self.low > min(
            self.open, self.close, self.high
        ):
            raise ValueError("OHLC values must satisfy low <= open/close <= high")
        return self


class Quote(BaseModel):
    symbol: str
    last_price: float = Field(gt=0)
    bid: float | None = Field(default=None, gt=0)
    ask: float | None = Field(default=None, gt=0)
    timestamp: datetime

    @property
    def spread_bps(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.ask - self.bid) / ((self.ask + self.bid) / 2) * 10_000


class MarketContext(BaseModel):
    nifty_trend: float = 0
    banknifty_trend: float = 0
    vix: float = Field(default=15, ge=0)
    advance_decline: float = Field(default=1, ge=0)


class Recommendation(BaseModel):
    symbol: str
    action: Action
    probability: float = Field(ge=0, le=1)
    entry: float | None = None
    stop_loss: float | None = None
    target: float | None = None
    quantity: int | None = Field(default=None, gt=0)
    score: float
    reasons: list[str]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ScanResponse(BaseModel):
    recommendations: list[Recommendation]
    message: str | None = None


class PaperOrder(BaseModel):
    symbol: str
    side: Action
    quantity: int = Field(gt=0)
    entry_price: float = Field(gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    target: float | None = Field(default=None, gt=0)
