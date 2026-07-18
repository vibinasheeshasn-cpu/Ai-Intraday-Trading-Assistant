from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from apscheduler.schedulers.background import BackgroundScheduler
from core.models import PaperOrder, ScanResponse
from scanner.service import Scanner
from paper_trading.service import broker
from core.config import get_settings
from notifications.whatsapp import send
import asyncio

scanner = Scanner()
scheduler = BackgroundScheduler(timezone="Asia/Kolkata")


@asynccontextmanager
async def lifespan(app):
    def daily_job():
        result = scanner.scan()
        settings = get_settings()
        if settings.whatsapp_enabled:
            asyncio.run(
                send(
                    settings.whatsapp_webhook_url,
                    result.recommendations,
                    settings.whatsapp_max_retries,
                )
            )

    scheduler.add_job(
        daily_job,
        "cron",
        day_of_week="mon-fri",
        hour=11,
        minute=0,
        id="daily_scan",
        replace_existing=True,
    )
    scheduler.start()
    yield
    scheduler.shutdown(wait=False)


app = FastAPI(title="AI Intraday Trading Assistant", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "mode": "paper-trading-only"}


@app.get("/api/v1/recommendations", response_model=ScanResponse)
def recommendations(limit: int = 100):
    if not 1 <= limit <= 1500:
        raise HTTPException(422, "limit must be 1..1500")
    return scanner.scan(limit)


@app.post("/api/v1/paper-orders")
def paper_order(order: PaperOrder):
    try:
        return broker.place(order)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/api/v1/paper-orders")
def paper_orders():
    return broker.trades()


@app.post("/api/v1/paper-orders/{trade_id}/close")
def close_paper_order(trade_id: int, exit_price: float):
    try:
        return broker.close(trade_id, exit_price)
    except KeyError:
        raise HTTPException(404, "Unknown paper trade")
    except ValueError as e:
        raise HTTPException(422, str(e))
