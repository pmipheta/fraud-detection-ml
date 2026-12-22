# Fraud Detection ML

**Cost-aware, calibrated credit-card fraud scoring — trained on a real public dataset and served behind a versioned FastAPI API.**

![Model comparison](reports/charts/model_comparison.png)

## Why this project exists

Fraud detection is not an accuracy problem. Fraud is **0.17%** of transactions, so a model can be 99.8% accurate and still be useless. This project optimises the thing that matters: **catching fraud at a controlled false-positive cost**, with calibrated probabilities and an explicit decision threshold.

It is a complete ML Engineering loop:

**data → leakage-safe time split → model comparison → probability calibration → cost-aware threshold → test evaluation → explainability → drift analysis → versioned API → tests**

## Dataset

ULB Credit Card Fraud Detection public dataset — 284,807 European cardholder transactions from September 2013.

- 492 frauds / 284,315 legitimate transactions
- 28 anonymised PCA features (V1–V28), Time, Amount, Class
- Raw data is downloaded from the public TensorFlow mirror and is not committed to git
- Original dataset credit: ULB Machine Learning Group

### Chronological split — no shuffle

| Split | Rows | Frauds | Time window |
| --- | ---: | ---: | --- |
| Train | 199,364 | 384 | earliest |
| Validation | 42,721 | 56 | middle |
| Test | 42,722 | 52 | latest |

All scaling, calibration and threshold decisions use train/validation only. The test set is evaluated once after decisions are frozen.

## Results

### Model selection (validation)

| Model | Validation PR-AUC | Validation ROC-AUC |
| --- | ---: | ---: |
| Logistic Regression · balanced | 0.8431 | 0.9820 |
| **LightGBM · balanced** | **0.8678** | **0.9839** |
| XGBoost · weighted | 0.8461 | 0.9931 |

LightGBM is selected by validation PR-AUC. XGBoost has a slightly higher test PR-AUC (0.7627 vs 0.7614), but it was not chosen using the test set.

### Final test performance at the cost threshold

- Model: LightGBM + Platt calibration
- Cost threshold: **0.04928**
- PR-AUC: **0.7614**
- ROC-AUC: **0.9776**
- Precision: **53.4%**
- Recall: **75.0%**
- F1: **0.624**
- FPR: **0.080%**
- TP 39 · FP 34 · FN 13 · TN 42,636

![Precision recall and confusion matrix](reports/charts/precision_recall_confusion.png)

### Cost-aware decision

Assumption: a missed fraud loses the transaction Amount; every flagged transaction costs a **$5 manual review**.

At the validation-selected threshold on test:

| Policy | Test cost |
| --- | ---: |
| Approve everything | $6,168.88 |
| **Model + cost threshold** | **$2,737.40** |
| Flag every transaction | $213,610.00 |

**55.6% lower fraud loss than approving everything**, while flagging only **73 of 42,722 transactions (0.17%)**.

![Cost threshold curve](reports/charts/cost_threshold.png)

### Calibration

Platt scaling is fitted on validation only. It preserves ranking, unlike isotonic regression on this tiny-positive validation set (isotonic produced only 20 distinct test probabilities and collapsed PR-AUC).

| Test metric | Raw LightGBM | Platt calibrated |
| --- | ---: | ---: |
| Brier score | 0.000489 | **0.000424** |
| Log loss | 0.003411 | **0.002829** |
| ECE (10 bins) | 0.000441 | **0.000211** |

![Calibration curve](reports/charts/calibration_curve.png)

### What drives predictions? SHAP

Top mean absolute SHAP features: **V8, V14, V4, V22, hour_sin, hour, V12, V26, Amount, V5**.

![SHAP top features](reports/charts/shap_top_features.png)

### Drift warning

A PSI comparison between train and chronological test shows **8 high-drift features** — including hour, hour_sin and hour_cos (PSI > 6) and several PCA features. That is expected with a time split over only two days and is a warning: **monitor drift and re-calibrate/re-train frequently in production**. The validation-selected 1% FPR threshold did not hold on test: it produced 1.27% FPR, so a fixed validation threshold is not a guarantee under temporal shift.

![Drift chart](reports/charts/drift_top_features.png)

## Scoring API

Start locally:

~~~powershell
python -m pip install -e ".[dev]"
uvicorn fraud_ml.service:app --host 127.0.0.1 --port 8020
~~~

Open **http://127.0.0.1:8020/docs** for Swagger UI.

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health | liveness + model loaded |
| GET | /model-info | version, threshold, features, test metrics, top global features |
| POST | /score | score one transaction |
| POST | /batch-score | score 1–1000 transactions |
| GET | /monitoring/summary | request count, flagged rate, score distribution window |

### Example

~~~powershell
curl.exe -X POST http://127.0.0.1:8020/score ^
  -H "Content-Type: application/json" ^
  --data-binary "@examples/high_risk_transaction.json"
~~~

Response shape:

~~~json
{
  "fraud_probability": 0.998757,
  "decision": "review",
  "risk_level": "high",
  "model_version": "fraud_lgbm_v1",
  "threshold": 0.04927689741451209,
  "review_cost_usd": 5.0
}
~~~

Decision rules:

- fraud_probability < 0.04928 → approve (low risk)
- 0.04928 ≤ probability < 0.5 → review (moderate risk)
- probability ≥ 0.5 → review (high risk)

## Serving latency

Measured locally on the same machine, 100 sequential single-row calls and one 1,000-row batch:

| Metric | Value |
| --- | ---: |
| Single request p50 | 4.08 ms |
| Single request p95 | 6.35 ms |
| Batch 1,000 total | 122.8 ms |
| Batch per row | 0.123 ms |

## Architecture

~~~mermaid
flowchart LR
    U[User / upstream service] --> API[FastAPI scoring API :8020]
    API --> V[Pydantic schema validation]
    V --> F[Feature builder: log Amount, hour sin/cos, V1–V28]
    F --> M[LightGBM classifier]
    M --> P[Platt calibration]
    P --> T{Cost threshold 0.049}
    T -->|below| A[approve]
    T -->|above| R[review]
    API --> MON[monitoring summary]
    OFF[Offline training: chronological split → model selection → calibration → threshold] --> M
~~~

## Project layout

~~~text
src/fraud_ml/
  data.py         chronological split + feature engineering
  metrics.py      PR-AUC, cost, calibration, threshold
  calibrate.py    Platt / isotonic comparison
  drift.py        PSI drift report
  schemas.py      strict request/response contracts
  service.py      FastAPI scoring service + model bundle loader
scripts/
  download_data.py
  train.py        train 3 models, calibrate, choose threshold, test once
  evaluate_plots.py  charts + SHAP + PSI
tests/            split leakage, metrics, calibration, API contracts
models/fraud_lgbm_v1.joblib   versioned model bundle
reports/          metrics, charts, SHAP, drift, latency
examples/         example transaction JSON
~~~

## Reproduce

~~~powershell
python scripts/download_data.py
python -m pip install -e ".[dev]"
python scripts/train.py
python scripts/evaluate_plots.py
python -m pytest -q
uvicorn fraud_ml.service:app --host 127.0.0.1 --port 8020
~~~

## Model card

See [MODEL_CARD.md](MODEL_CARD.md).

## Limitations and responsible use

- This is a **portfolio ML system**, not a real financial decision system.
- Dataset is anonymised PCA data from 2013; no merchant, device, customer history or chargeback feedback.
- Test set has only 52 frauds, so metrics have wide uncertainty.
- Cost assumption ($5 review, full Amount loss on missed fraud) is a demonstration assumption; a real deployment needs business-owned cost curves.
- Strong temporal drift was measured; monitor PSI, score distribution and precision-at-review continuously.
- Do not use as the sole basis for denying transactions or people; human review and fairness audits are required.
