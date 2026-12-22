# Fraud Detection ML

**Cost-aware, calibrated credit-card fraud scoring — trained on a real public dataset and served behind a versioned FastAPI API.**

![Fraud Lens product demo](reports/screenshots/fraud_lens.png)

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

### Model selection · 11-model bake-off

All models use the same chronological split and the same 33 engineered features.

| Rank | Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Fit sec | Recall @1% FPR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **RandomForest balanced** | **0.8744** | **0.7794** | 0.9523 | 20.21 | 0.846 |
| 2 | CatBoost balanced | 0.8679 | 0.7573 | 0.9745 | 7.85 | 0.808 |
| 3 | LightGBM balanced | 0.8678 | 0.7614 | 0.9776 | 4.85 | 0.788 |
| 4 | ExtraTrees balanced | 0.8582 | 0.7695 | 0.9679 | 4.20 | 0.808 |
| 5 | LDA | 0.8561 | 0.7509 | 0.9688 | 0.23 | 0.808 |
| 6 | XGBoost weighted | 0.8460 | 0.7627 | 0.9773 | 3.76 | 0.827 |
| 7 | Logistic Regression balanced | 0.8431 | 0.7150 | 0.9768 | 0.46 | 0.808 |
| 8 | HistGradientBoosting balanced | 0.8374 | 0.7180 | 0.9733 | 19.44 | 0.827 |
| 9 | SGD Logistic balanced | 0.6340 | 0.6461 | 0.9747 | 1.85 | 0.808 |
| 10 | DecisionTree balanced | 0.5068 | 0.4308 | 0.8550 | 7.16 | 1.000 |
| 11 | GaussianNB | 0.0500 | 0.0558 | 0.9576 | 0.10 | 0.615 |

RandomForest is selected strictly by validation PR-AUC. On test it also has the highest PR-AUC (0.7794). XGBoost has the highest test ROC-AUC (0.9776), but ROC-AUC is misleading under extreme imbalance and it was not selected using test data. GaussianNB is a warning: ROC-AUC 0.958 looks decent while PR-AUC is 0.050 — use precision-recall metrics for rare events.

Full leaderboard: [reports/MODEL_COMPARISON.md](reports/MODEL_COMPARISON.md) · [reports/model_comparison.csv](reports/model_comparison.csv)

#### Model comparison graphs

![All 11 models PR-AUC comparison](reports/charts/model_comparison.png)

![ROC curves all 11 models](reports/charts/roc_curves_all_models.png)

![Precision recall curves all 11 models](reports/charts/pr_curves_all_models.png)

![Recall at 1% FPR budget for all models](reports/charts/model_recall_at_1pct_fpr.png)

![Training time by model](reports/charts/model_training_time.png)

### Final test performance at the cost threshold

- Model: RandomForest (200 trees, depth 16) + Platt calibration
- Cost threshold: **0.17151**
- PR-AUC: **0.7794**
- ROC-AUC: **0.9523**
- Precision: **82.98%**
- Recall: **75.0%**
- F1: **0.788**
- FPR: **0.019%**
- TP 39 · FP 8 · FN 13 · TN 42,662

![Precision recall and confusion matrix](reports/charts/precision_recall_confusion.png)

### Cost-aware decision

Assumption: a missed fraud loses the transaction Amount; every flagged transaction costs a **$5 manual review**.

At the validation-selected threshold on test:

| Policy | Test cost |
| --- | ---: |
| Approve everything | $6,168.88 |
| **Model + cost threshold** | **$2,607.40** |
| Flag every transaction | $213,610.00 |

**57.73% lower fraud loss than approving everything**, while flagging only **47 of 42,722 transactions (0.110%)**.

![Cost threshold curve](reports/charts/cost_threshold.png)

### Calibration

Platt scaling is fitted on validation only. It preserves ranking; isotonic regression was compared but rejected because the rare positive count produces too few distinct probability values.

| Test metric | Raw LightGBM | Platt calibrated |
| --- | ---: | ---: |
| Brier score | 0.000400 | **0.000378** |
| Log loss | 0.003878 | **0.003162** |
| ECE (10 bins) | 0.001149 | **0.000213** |

![Calibration curve](reports/charts/calibration_curve.png)

### What drives predictions? SHAP

Top mean absolute SHAP features for the RandomForest winner: **V12, V14, V4, V11, V10, V17, V16, V3, V7, V1**.

![SHAP top features](reports/charts/shap_top_features.png)

### Drift warning

A PSI comparison between train and chronological test shows **8 high-drift features** — including hour, hour_sin and hour_cos (PSI > 6) and several PCA features. That is expected with a time split over only two days and is a warning: **monitor drift and re-calibrate/re-train frequently in production**. The validation-selected 1% FPR threshold did hold on test at 0.916% FPR with 84.6% recall, but this is not a guarantee under future temporal shift.

![Drift chart](reports/charts/drift_top_features.png)

## IEEE-CIS external validation

Report: [IEEE_EXTERNAL_VALIDATION.md](reports/IEEE_EXTERNAL_VALIDATION.md) · metrics: [reports/ieee_external_validation.json](reports/ieee_external_validation.json)

Second real dataset: **IEEE-CIS train_transaction** — 590,540 transactions, 20,663 frauds (3.499%), chronological 70/15/15 split with **3,083 frauds in test**. Shared schema: TransactionDT→Time, TransactionAmt→Amount, V1–V28; missing V1–V28 (26.4%) median-imputed from training only.

### Frozen ULB model — zero-shot

| Metric | Value |
| --- | ---: |
| PR-AUC | 0.0402 (prevalence 0.0348) |
| ROC-AUC | 0.5156 |
| Recall at ULB threshold 0.1715 | 0% (flagged 0) |
| Cost | $469,608.52 = approve-all |

**The frozen ULB model does not transport.** The shared V1–V28 column names are not the same feature space: ULB V1–V28 are PCA components, IEEE V1–V28 are Vesta engineered features.

### Frozen ULB model — Platt recalibration on IEEE validation

PR-AUC stays 0.0402 because calibration cannot change ranking. Threshold 0.0338 flags **all 88,581** test rows (recall 100%, FPR 100%). Calibration alone cannot rescue a failed feature transfer.

### Dataset-native retrain — same pipeline

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | FPR | Test cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest | 0.1629 | 0.1746 | 0.7648 | 8.14% | 65.20% | 26.5% | $272,341.82 |
| LightGBM | 0.1880 | 0.1859 | 0.7756 | 8.29% | 67.66% | 27.0% | $266,426.05 |
| **CatBoost** | **0.1918** | **0.1792** | **0.7798** | **9.36%** | **62.34%** | **21.8%** | **$265,143.91** |

CatBoost wins validation PR-AUC and test PR-AUC 0.1792 is 5.15× prevalence — but far below ULB's 0.7794. The methodology transfers; the ULB-trained model and absolute performance do not. IEEE SHAP top features: V10, V11, V15, amount_log1p, Amount, V16, hour_sin, V12, V13, V19.

![IEEE external comparison](reports/charts/ieee_external_model_comparison.png)

![IEEE external PR curve](reports/charts/ieee_external_pr_curve.png)

![IEEE external SHAP](reports/charts/ieee_external_shap.png)

## Reliability & uncertainty

See the full [RELIABILITY_REPORT.md](reports/RELIABILITY_REPORT.md) and machine-readable [reports/bootstrap_ci.json](reports/bootstrap_ci.json) + [reports/rolling_backtest.json](reports/rolling_backtest.json).

### 1,000-resample bootstrap on the frozen test set

| Metric | Estimate | 95% CI |
| --- | ---: | --- |
| PR-AUC | **0.779** | [0.679, 0.876] |
| Precision | **0.830** | [0.723, 0.930] |
| Recall | **0.750** | [0.635, 0.865] |
| F1 | **0.788** | [0.700, 0.869] |
| Cost (USD) | **2,607.40** | [533.47, 5,587.77] |
| Flagged rate | **0.110%** | [0.091%, 0.129%] |

Stratified bootstrap within class keeps all 52 frauds and 42,670 legit transactions represented in every resample.

**Is RandomForest actually better than LightGBM?** Paired bootstrap on identical resampled rows: PR-AUC difference **+0.0180**, 95% CI **[-0.0051, +0.0456]**, RandomForest higher in **92%** of resamples. The CI crosses zero, so the honest answer is **no clear winner** on the original test split.

### Rolling-origin backtest · all 11 models

Expanding-window time-series validation: 8 chronological blocks; 4 folds train on blocks 0..2+i, validate 3+i and test 4+i.

| Rank | Model | Mean test PR-AUC | Std |
| ---: | --- | ---: | ---: |
| 1 | RandomForest | **0.7969** | ±0.0609 |
| 2 | LightGBM | **0.7939** | ±0.0653 |
| 3 | XGBoost | 0.7799 | ±0.0619 |
| 4 | LDA | 0.7795 | ±0.0863 |
| 5 | ExtraTrees | 0.7778 | ±0.0817 |
| 6 | CatBoost | 0.7766 | ±0.0701 |
| 7 | HistGB | 0.7410 | ±0.0823 |
| 8 | Logistic | 0.7064 | ±0.0862 |
| 9 | DecisionTree | 0.5458 | ±0.0703 |
| 10 | SGD Logistic | 0.4273 | ±0.1767 |
| 11 | GaussianNB | 0.0726 | ±0.0518 |

RandomForest wins the original split but only **2 of 4 rolling folds** against LightGBM (mean difference +0.0030). The safe conclusion: **RandomForest and LightGBM are effectively tied; RandomForest is a reasonable point-estimate winner, not a decisively superior model.**

The validation-bootstrap threshold interval is wide: **0.1715–0.5669**, showing that threshold selection is one of the least stable parts of the system. Recalibrate/re-select thresholds per window.

![Bootstrap PR-AUC confidence intervals](reports/charts/bootstrap_ci_pr_auc.png)

![RandomForest metric confidence intervals](reports/charts/bootstrap_winner_metrics.png)

![Rolling-origin mean PR-AUC](reports/charts/rolling_backtest_pr_auc.png)

![Rolling-origin fold heatmap](reports/charts/rolling_backtest_heatmap.png)

## Decision policy stress test

See [DECISION_POLICY.md](reports/DECISION_POLICY.md) and [reports/decision_policy.json](reports/decision_policy.json).

- Cost sensitivity: at a $1 review cost the validation-optimal threshold is 0.1470; for $2–$50 it stays at **0.1715**. Review cost mostly changes the cost level, not the threshold.
- Review capacity (alerts per 10,000): at **10 alerts** → recall 73.1%, precision 95.0%; at **25 alerts** → recall 78.8%, precision 43.2%; at **100 alerts** → recall 84.6%, precision 11.5%.
- Bootstrap-mean threshold **0.2269** gave test cost **$2,602.40**, precision **84.8%**, recall **75%** vs point threshold $2,607.40 / 83.0% / 75%.
- The conservative bootstrap-upper-95 threshold 0.5669 gave cost $3,101.92, precision 97.2%, recall 67.3%.
- Validation-bootstrap threshold 95% interval is **0.1715–0.5669**; threshold selection is unstable with only 56 validation frauds.

![Decision cost sensitivity](reports/charts/decision_cost_sensitivity.png)

![Review capacity tradeoff](reports/charts/decision_review_capacity.png)

## No-hour feature ablation & rolling calibration

See [DRIFT_ABLATION.md](reports/DRIFT_ABLATION.md) and [reports/drift_ablation.json](reports/drift_ablation.json).

| Variant | Features | Test PR-AUC | Threshold | Test cost | Rolling mean PR-AUC | Rolling mean cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 33 | 0.7794 | 0.1715 | $2,607.40 | 0.7969 ± 0.0609 | $3,511.25 ± $2,456.44 |
| No hour | 30 | 0.7832 | 0.1238 | $2,627.40 | 0.7969 ± 0.0646 | $3,135.03 ± $2,148.00 |

Removing hour, hour_sin and hour_cos removes the largest PSI drifts (8 → 5 high-PSI features), but does **not** improve rolling PR-AUC stability and slightly worsens calibration. We keep the full model and report the ablation honestly.

Per-fold Platt calibration reduces mean ECE from **0.00178 → 0.00060** (full model) but fold thresholds remain unstable (0.0064–0.6724). Recalibrate and re-select thresholds per window; do not treat 0.1715 as a universal threshold.

![Full vs no-hour ablation](reports/charts/ablation_full_vs_nohour.png)

![Rolling calibration](reports/charts/rolling_calibration_ablation.png)

## Persistent monitoring & delayed labels

- Durable Postgres when FRAUD_DATABASE_URL is set; otherwise SQLite at data/monitoring.sqlite3 (FRAUD_MONITOR_DB).
- Render Blueprint creates free Postgres database fraud-lens-db and injects FRAUD_DATABASE_URL.
- Postgres integration is tested against a real Postgres 16 service in CI.
- Every /score and /batch-score response includes a prediction_id.
- POST /feedback attaches a delayed label (label: 0 or 1, source).
- GET /monitoring/summary recomputes request count, flagged rate, score p95, labeled count, observed fraud rate, labeled precision/recall, calibration gap and Brier score.
- GET /monitoring/recent?limit=20 returns recent predictions and labels.
- Open **http://127.0.0.1:8020/monitoring** for the persistent reviewer dashboard.

~~~powershell
curl.exe -X POST http://127.0.0.1:8020/feedback ^
  -H "Content-Type: application/json" ^
  -d "{\"prediction_id\": 1, \"label\": 1, \"source\": \"chargeback\"}"
~~~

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
| POST | /feedback | attach delayed label to a prediction |
| GET | /monitoring/summary | persistent requests, flagged rate, labeled precision/recall, calibration gap |
| GET | /monitoring/recent?limit=20 | recent predictions and delayed labels |
| GET | /monitoring | reviewer dashboard UI |

### Example

~~~powershell
curl.exe -X POST http://127.0.0.1:8020/score ^
  -H "Content-Type: application/json" ^
  --data-binary "@examples/high_risk_transaction.json"
~~~

Response shape:

~~~json
{
  "fraud_probability": 0.962928,
  "decision": "review",
  "risk_level": "high",
  "model_version": "fraud_risk_v2",
  "threshold": 0.1715113635336917,
  "review_cost_usd": 5.0,
  "prediction_id": 1
}
~~~

Decision rules:

- fraud_probability < 0.1715 → approve (low risk)
- 0.1715 ≤ probability < 0.5 → review (moderate risk)
- probability ≥ 0.5 → review (high risk)

## Serving latency

Measured locally on the same machine, 100 sequential single-row calls and one 1,000-row batch:

| Metric | Value |
| --- | ---: |
| Single request p50 | 32.76 ms |
| Single request p95 | 49.89 ms |
| Batch 1,000 total | 48.0 ms |
| Batch per row | 0.048 ms |

## Architecture

~~~mermaid
flowchart LR
    U[User / upstream service] --> API[FastAPI scoring API :8020]
    API --> V[Pydantic schema validation]
    V --> F[Feature builder: log Amount, hour sin/cos, V1–V28]
    F --> M[RandomForest classifier]
    M --> P[Platt calibration]
    P --> T{Cost threshold 0.1715}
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
  decision.py     alert-capacity thresholds + policy evaluation
  reliability.py  stratified bootstrap + paired model comparison
  monitoring.py   SQLite prediction log + delayed labels + summaries
  model_zoo.py    11-model factory
  schemas.py      strict request/response contracts
  service.py      FastAPI scoring service + model bundle loader + feedback routes
scripts/
  download_data.py
  train.py        train 3 models, calibrate, choose threshold, test once
  evaluate_plots.py  charts + SHAP + PSI
tests/            split leakage, metrics, calibration, API contracts
models/fraud_risk_v2.joblib   versioned model bundle
reports/          metrics, charts, SHAP, drift, latency
examples/         example transaction JSON
~~~

## Reproduce

~~~powershell
python scripts/download_data.py
python -m pip install -e ".[dev]"
python scripts/download_ieee.py
python scripts/ieee_external_validation.py
python scripts/train.py
python scripts/evaluate_plots.py
python scripts/compare_models.py
python scripts/reliability.py
python scripts/rolling_backtest.py
python scripts/reliability_report.py
python scripts/decision_policy.py
python scripts/drift_ablation.py
python -m pytest --cov=fraud_ml --cov-report=term-missing -q
uvicorn fraud_ml.service:app --host 127.0.0.1 --port 8020
~~~

## Product demo

Open http://127.0.0.1:8020/demo for the Fraud Lens playground: edit a transaction JSON, load high-risk or legit examples, score it, and see the calibrated probability, cost-based decision, risk level and model metrics.

Open http://127.0.0.1:8020/test-lab for 12 curated real holdout cases — 7 fraud / 5 legit — with per-case scoring and a Run all 12 summary (TP/FN/FP/TN and expected-decision match).

![Test Lab](reports/screenshots/test_lab.png)

Open http://127.0.0.1:8020/monitoring for the persistent monitoring dashboard and delayed-label feedback.

![Persistent monitoring dashboard](reports/screenshots/monitoring.png)

## Deployment & security

See [DEPLOYMENT.md](DEPLOYMENT.md), [.env.example](.env.example), [render.yaml](render.yaml) and [docker-compose.yml](docker-compose.yml).

~~~powershell
copy .env.example .env    # replace both keys with long random values
docker compose up -d --build
~~~

- Hardened Docker image: non-root user, healthcheck, runtime-only dependencies, SQLite volume
- Admin API key: full access to /batch-score, /feedback and /monitoring/*
- Public demo API key: injected into /demo HTML; limited to single /score calls
- X-API-Key or Authorization: Bearer supported
- In-process sliding-window rate limit (default 120/min per client IP)
- Request body size limit (default 2 MB → HTTP 413)
- CORS allowlist via FRAUD_ALLOWED_ORIGINS
- X-Request-ID on every response + structured JSON access logs
- Security headers: nosniff, no-referrer
- Uvicorn proxy headers enabled behind a TLS reverse proxy
- Render Blueprint included for a permanent public HTTPS CPU deployment

The monitoring dashboard asks for the admin API key in the header. The demo page uses the limited public demo key automatically.

## Tests

- **1,238 pytest test cases passing**
- **96% line coverage** of src/fraud_ml
- 53 scenario / integration tests plus 1,185 parameterized property cases
- property cases cover every raw feature across numeric perturbations, all schema feature boundaries, 450 randomized cost-threshold / FPR-budget / calibration invariants
- scenario tests cover chronological split leakage, feature engineering, metrics, cost threshold, calibration, PSI drift, schema validation, batch limits, demo assets, live API behavior, bootstrap CIs, rolling calibration, decision policy and persistent monitoring/feedback

## Model card

See [MODEL_CARD.md](MODEL_CARD.md).

## Limitations and responsible use

- This is a **portfolio ML system**, not a real financial decision system.
- ULB dataset is anonymised PCA data from 2013; no merchant, device, customer history or chargeback feedback.
- ULB test set has only 52 frauds, so its metrics have wide uncertainty.
- IEEE-CIS external validation used only 33 shared numeric features; richer card/email/identity/C/D/M features were not used. The frozen ULB model does not transfer; native retrain test PR-AUC is 0.179, far below ULB.
- Cost assumption ($5 review, full Amount loss on missed fraud) is a demonstration assumption; a real deployment needs business-owned cost curves.
- Strong temporal drift was measured; monitor PSI, score distribution and precision-at-review continuously.
- Do not use as the sole basis for denying transactions or people; human review and fairness audits are required.
