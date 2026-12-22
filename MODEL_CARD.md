# Model Card — fraud_lgbm_v1

## Overview

- **Model type:** LightGBM binary classifier + Platt probability calibration
- **Version:** fraud_lgbm_v1
- **Task:** score a credit-card transaction as fraud probability
- **Threshold:** 0.04927689741451209 (chosen on validation cost)
- **Training framework:** scikit-learn, LightGBM 4.7.0, XGBoost 3.4.1, SHAP 0.54.1
- **Artifact:** models/fraud_lgbm_v1.joblib (base model + calibrator + threshold + feature list)

## Intended use

Educational and portfolio demonstration of an end-to-end, cost-aware fraud scoring service.

It can be used to:

- demonstrate a calibrated ML scoring API
- compare imbalanced classification models
- explore cost-based threshold selection
- explain predictions with SHAP
- monitor drift on chronological splits

It should **not** be used for real card authorization, account closure, law-enforcement decisions or any adverse action without human review, fairness analysis and domain governance.

## Data

- **Dataset:** ULB Credit Card Fraud Detection (Kaggle / ULB Machine Learning Group, 2013)
- **Rows:** 284,807
- **Frauds:** 492 (0.1727%)
- **Features:** Time, Amount, V1–V28 (anonymised PCA)
- **Raw data:** not committed; download script fetches the public TensorFlow mirror
- **Split:** chronological 70% / 15% / 15% (train earliest, test latest; no shuffle)
- **Train / val / test rows:** 199,364 / 42,721 / 42,722
- **Frauds per split:** 384 / 56 / 52

### Feature engineering

- raw V1–V28
- Amount
- amount_log1p = log(1 + Amount)
- hour = (Time // 3600) mod 24
- hour_sin, hour_cos

No target-derived features. All feature transforms are deterministic and shared between training and serving.

## Architecture

1. FastAPI / Pydantic validation
2. deterministic feature builder
3. LightGBM classifier (400 trees, learning rate 0.05, 31 leaves, balanced class weight)
4. Platt calibration fitted on validation predictions
5. cost-aware threshold → approve or review
6. in-memory monitoring summary

## Model selection

| Model | Validation PR-AUC | Validation ROC-AUC | Fit seconds |
| --- | ---: | ---: | ---: |
| Logistic Regression balanced | 0.8431 | 0.9820 | 0.63 |
| **LightGBM balanced** | **0.8678** | **0.9839** | 4.19 |
| XGBoost weighted | 0.8461 | 0.9931 | 2.92 |

Selection was based only on validation PR-AUC. Test metrics were evaluated once after selection, calibration and threshold choice were frozen.

## Test metrics at the selected threshold

- PR-AUC: 0.7614
- ROC-AUC: 0.9776
- Precision: 0.53425
- Recall: 0.75
- F1: 0.624
- FPR: 0.0008
- TP 39, FP 34, FN 13, TN 42,636

The test PR-AUC is lower than validation PR-AUC (0.8678), which is consistent with temporal distribution shift. XGBoost had a nearly identical test PR-AUC (0.76266) but a lower validation PR-AUC; it was not selected using test data.

## Cost assumption and threshold

- Missed fraud (FN): loss equal to transaction Amount
- Every flagged transaction (TP or FP): $5 manual review cost
- Threshold chosen by minimising total validation cost

| Policy | Test cost |
| --- | ---: |
| Approve everything | $6,168.88 |
| **Model + cost threshold** | **$2,737.40** |
| Flag everything | $213,610.00 |

The threshold is not a universal fraud policy; it depends on the review-cost assumption. Recalculate it for a real operating environment.

## Calibration

- Raw LightGBM test Brier: 0.000489; Platt: **0.000424**
- Raw test ECE: 0.000441; Platt: **0.000211**
- Platt scaling chosen for final model because it preserved ranking; isotonic on only 56 validation positives produced 20 distinct probabilities and reduced test PR-AUC to ~0.711.

## Explainability

Top global SHAP features on 1,000 deterministic test rows: V8, V14, V4, V22, hour_sin, hour, V12, V26, Amount, V5. See reports/shap_top_features.json and reports/charts/shap_top_features.png.

SHAP explanations are associative, not causal. They must not be used as proof that a feature caused fraud.

## Drift monitoring

Train-vs-test PSI shows 8 high-drift features (threshold 0.25), including hour, hour_cos, hour_sin, V1, V3, V28, V11 and V25. This is expected with a short two-day chronological split and indicates a need for:

- regular recalibration
- rolling retraining
- monitoring score distribution and flagged rate
- reviewing precision at the alert budget
- a validation-selected 1% FPR threshold did not hold on test (1.27% FPR)

## Limitations

- only 52 frauds in test → wide confidence intervals
- anonymised PCA features are not human-interpretable
- no customer/device/merchant context or chargeback feedback
- time-of-day features drift strongly between splits
- labels may be incomplete
- performance may degrade on another geography, bank, product or time period
- cost curve is an illustrative assumption
- not fairness-audited
- no authentication/TLS in this demo service
- not a substitute for a real fraud operations program

## Ethical and safety notes

- Do not use for real adverse financial decisions without governance, human review and bias evaluation.
- Avoid using group-protected attributes; none are present here, but proxies may exist in PCA features.
- A false positive is a customer friction cost; a false negative is a fraud loss. The $5 review cost is a modelling assumption, not a claim about customers.
- Keep a human in the loop for review decisions.

## Reproducibility

~~~powershell
python scripts/download_data.py
python -m pip install -e ".[dev]"
python scripts/train.py
python scripts/evaluate_plots.py
python -m pytest -q
~~~

Metrics: reports/training_metrics.json. Charts: reports/charts/. Drift: reports/drift_report.json. Latency: reports/latency_benchmark.json.
