FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FRAUD_PROJECT_ROOT=/app FRAUD_MONITOR_DB=/app/data/monitoring.sqlite3
WORKDIR /app

COPY pyproject.toml README.md MODEL_CARD.md ./
COPY src ./src
COPY models ./models
COPY reports ./reports
COPY examples ./examples

RUN pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8020
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8020/health', timeout=3)"
CMD ["uvicorn", "fraud_ml.service:app", "--host", "0.0.0.0", "--port", "8020", "--proxy-headers", "--forwarded-allow-ips=*", "--log-level", "info"]
