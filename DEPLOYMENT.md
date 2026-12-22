# Deployment & security

## Local Docker Compose

1. Copy .env.example to .env and replace both keys with long random values.
2. Run:

~~~powershell
docker compose up -d --build
~~~

Open:

- http://127.0.0.1:8020/demo — Fraud Lens scoring page
- http://127.0.0.1:8020/monitoring — monitoring dashboard (admin API key required)
- http://127.0.0.1:8020/docs — Swagger UI

The container runs as a non-root user, has a healthcheck, and stores SQLite data in the fraud_data volume.

## Public hosting: Render Blueprint

The repo includes render.yaml. Connect the repo to Render and choose Blueprint; Render will generate values for FRAUD_API_KEY and FRAUD_DEMO_API_KEY.

Important:

- FRAUD_DEMO_API_KEY is injected into the /demo HTML and is intentionally public; it is limited to single /score calls.
- FRAUD_API_KEY is the admin key for /batch-score, /feedback and /monitoring/*. Never commit it.
- Render Blueprint now creates a free Postgres database (fraud-lens-db) and injects FRAUD_DATABASE_URL. Monitoring uses Postgres automatically when that variable is set; otherwise SQLite.
- Render free instances may use ephemeral storage; for SQLite, attach a persistent disk or switch to Postgres. Without durable storage, monitoring resets on deploy/restart.
- Set FRAUD_ALLOWED_ORIGINS only if another origin calls the API. Same-origin pages need no CORS setting.
- The demo API is intentionally rate limited and should be treated as a portfolio demo, not a regulated fraud service.

## Public hosting: Hugging Face Docker Space

Create a Docker Space from this repo, set the same environment variables as Render, expose port 8020, and mount persistent storage if you need monitoring data to survive restarts. The app reads FRAUD_API_KEY, FRAUD_DEMO_API_KEY, FRAUD_MONITOR_DB, FRAUD_RATE_LIMIT_PER_MINUTE, FRAUD_MAX_REQUEST_BYTES and FRAUD_ALLOWED_ORIGINS from the environment.

## Security controls in this repo

- API keys: X-API-Key or Authorization: Bearer
- Role separation: public demo key for /score only; admin key for batch, feedback and monitoring
- In-process sliding-window rate limit (default 120/min per client IP)
- Request body size limit (default 2 MB, HTTP 413)
- CORS allowlist via FRAUD_ALLOWED_ORIGINS
- X-Request-ID on every response, structured JSON access logs
- Security headers: nosniff and no-referrer
- Uvicorn proxy headers enabled behind a TLS reverse proxy
- Non-root Docker user and healthcheck
- SQLite prediction/feedback audit log on a Docker volume
- No raw data committed; the ULB dataset is public/anonymised
- No real cardholder data should be sent to this demo

## Production caveats

- The rate limiter is in-process: use a single worker or move to Redis for multi-worker deployments.
- API key auth is static env-secret auth; use an identity provider for real production.
- SQLite is fine for a demo; use Postgres for multi-instance production.
- TLS is terminated by the host/reverse proxy.
- Add legal/privacy review before handling real transaction data.

## Postgres monitoring

Set FRAUD_DATABASE_URL to a Postgres connection string (postgresql://...). The app auto-creates the predictions table and uses the same feedback/summary API. Render Blueprint creates fraud-lens-db and injects the internal connection string. Local test: docker run --name fraud-pg -e POSTGRES_USER=fraud -e POSTGRES_PASSWORD=fraud -e POSTGRES_DB=fraud -p 55432:5432 -d postgres:16-alpine.
