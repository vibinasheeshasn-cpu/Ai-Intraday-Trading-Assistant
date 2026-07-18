# Deployment

Run `docker compose up --build`. Keep secrets in a managed secret store, use PostgreSQL backups, TLS behind a reverse proxy, structured logs, monitoring, and a licensed market/news provider. The scheduler runs weekdays at 11:00 Asia/Kolkata and sends an idempotent, retrying webhook notification only when `WHATSAPP_ENABLED=true`. Scale scan workers only after respecting provider rate limits. Do not deploy with `DATA_PROVIDER=synthetic`.
