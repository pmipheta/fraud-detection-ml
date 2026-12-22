FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md MODEL_CARD.md ./
COPY src ./src
COPY models ./models
COPY reports ./reports
COPY examples ./examples

RUN pip install --no-cache-dir .

EXPOSE 8020
CMD ["uvicorn", "fraud_ml.service:app", "--host", "0.0.0.0", "--port", "8020"]
