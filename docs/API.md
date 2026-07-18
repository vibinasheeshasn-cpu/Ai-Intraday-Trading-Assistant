# API

`GET /health` reports service status. `GET /api/v1/recommendations?limit=100` performs a bounded scan. `POST /api/v1/paper-orders` accepts `{symbol, side, quantity, entry_price, stop_loss, target}`; `POST /api/v1/paper-orders/{trade_id}/close?exit_price=...` closes a paper position; `GET /api/v1/paper-orders` lists them. Interactive OpenAPI documentation is at `/docs`.
