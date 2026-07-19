"""Typed runtime configuration; secrets are supplied only through environment variables."""

from functools import lru_cache
from pydantic import Field, HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_env: str = "development"
    database_url: str = "sqlite:///./intraday.db"
    redis_url: str = "redis://localhost:6379/0"
    data_provider: str = "yfinance"
    upstox_access_token: str = ""
    upstox_base_url: HttpUrl = "https://api.upstox.com/v2/"
    universe_symbols: str = (
        "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS,ICICIBANK.NS,"
        "SBIN.NS,BHARTIARTL.NS,LT.NS,ITC.NS,HINDUNILVR.NS,"
        "BAJFINANCE.NS,AXISBANK.NS,KOTAKBANK.NS,ULTRACEMCO.NS,"
        "MARUTI.NS,HEROMOTOCO.NS,TITAN.NS,POWERGRID.NS,NTPC.NS"
    )
    news_provider: str = "none"
    news_api_key: str = ""
    universe_size: int = Field(default=25, ge=1, le=1500)
    scan_workers: int = Field(default=16, ge=1, le=64)
    min_confidence: float = Field(default=0.70, ge=0, le=1)
    min_risk_reward: float = Field(default=1.5, gt=0)
    max_atr_pct: float = Field(default=0.05, gt=0)
    min_relative_volume: float = Field(default=0.8, gt=0)
    max_spread_bps: float = Field(default=25, gt=0)
    risk_per_trade_pct: float = Field(default=0.005, gt=0, le=0.05)
    whatsapp_enabled: bool = False
    whatsapp_webhook_url: str = ""
    whatsapp_max_retries: int = Field(default=3, ge=1, le=10)
    timezone: str = "Asia/Kolkata"


@lru_cache
def get_settings() -> Settings:
    return Settings()
