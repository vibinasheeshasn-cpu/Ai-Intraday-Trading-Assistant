# AI Intraday Trading Assistant

Paper-trading-only, configurable NSE/BSE intraday research and recommendation service. It ranks liquid symbols with technical, structure, market-context and news features, then returns at most five trade ideas. It deliberately emits `No High Confidence Trade Today` when gates are not met.

## Quick start

```bash
cp .env.example .env
docker compose up --build
# API: http://localhost:8000/docs  Dashboard: http://localhost:8501
```

For local development: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`; run `uvicorn backend.main:app --reload` and `streamlit run dashboard/app.py`.

## Safety

This is educational decision support and paper trading only; it contains no brokerage order endpoint. Validate data, compliance obligations, taxes, and risk independently. Historical performance is not predictive.

## Architecture

```mermaid
flowchart LR
 P[Market data provider] --> S[Universe scanner]
 N[News provider] --> F[Feature pipeline]
 M[Market context] --> F
 S --> F --> D[Decision & risk gates] --> DB[(PostgreSQL)]
 D --> API[FastAPI] --> UI[Streamlit]
 D --> W[WhatsApp notifier]
```

See `docs/INSTALLATION.md`, `docs/DEPLOYMENT.md`, `docs/API.md`, and `docs/ARCHITECTURE.md`.

## Data and credentials

`DATA_PROVIDER=upstox` activates the Upstox adapter and requires `UPSTOX_ACCESS_TOKEN` plus `UNIVERSE_SYMBOLS` (approved, liquid instrument keys); it will not silently fall back to synthetic data. News uses public GDELT by default or NewsAPI when `NEWS_PROVIDER=newsapi` and `NEWS_API_KEY` is set. Supply a licensed, pre-screened NSE universe before running a live scan.
