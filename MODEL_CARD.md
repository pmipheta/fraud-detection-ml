# Model Card — fraud_risk_v2

## Overview

- **Model type:** RandomForest binary classifier (200 trees, depth 16) + Platt probability calibration
- **Version:** fraud_risk_v2
- **Task:** score a credit-card transaction as fraud probability
- **Threshold:** 0.1715113635336917 (chosen on validation cost)
- **Training framework:** scikit-learn, LightGBM 4.7.0, XGBoost 3.4.1, CatBoost, SHAP 0.54.1
- **Artifact:** models/fraud_risk_v2.joblib (base model + calibrator + threshold + feature list)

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
3. RandomForest classifier (200 trees, max depth 16, balanced_subsample class weight)
4. Platt calibration fitted on validation predictions
5. cost-aware threshold → approve or review
6. in-memory monitoring summary

## Model selection

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| **RandomForest balanced** | **0.8744** | **0.7794** | 0.9523 | 20.21 |
| CatBoost balanced | 0.8679 | 0.7573 | 0.9745 | 7.85 |
| LightGBM balanced | 0.8678 | 0.7614 | 0.9776 | 4.85 |
| ExtraTrees balanced | 0.8582 | 0.7695 | 0.9679 | 4.20 |
| LDA | 0.8561 | 0.7509 | 0.9688 | 0.23 |
| XGBoost weighted | 0.8460 | 0.7627 | 0.9773 | 3.76 |
| Logistic Regression balanced | 0.8431 | 0.7150 | 0.9768 | 0.46 |
| HistGradientBoosting balanced | 0.8374 | 0.7180 | 0.9733 | 19.44 |
| SGD Logistic balanced | 0.6340 | 0.6461 | 0.9747 | 1.85 |
| DecisionTree balanced | 0.5068 | 0.4308 | 0.8550 | 7.16 |
| GaussianNB | 0.0500 | 0.0558 | 0.9576 | 0.10 |

Selection was based only on validation PR-AUC. Test metrics were evaluated once after selection, calibration and threshold choice were frozen.

## Test metrics at the selected threshold

- PR-AUC: 0.77938
- ROC-AUC: 0.95228
- Precision: 0.82979
- Recall: 0.75
- F1: 0.788
- FPR: 0.00019
- TP 39, FP 8, FN 13, TN 42,662

The test PR-AUC is lower than validation PR-AUC (0.8744), consistent with temporal distribution shift. RandomForest had the highest test PR-AUC too (0.77938). XGBoost had the highest test ROC-AUC (0.97757) but lower PR-AUC and was not selected using test data.

## Cost assumption and threshold

- Missed fraud (FN): loss equal to transaction Amount
- Every flagged transaction (TP or FP): $5 manual review cost
- Threshold chosen by minimising total validation cost

| Policy | Test cost |
| --- | ---: |
| Approve everything | $6,168.88 |
| **Model + cost threshold** | **$2,607.40** |
| Flag everything | $213,610.00 |

The threshold is not a universal fraud policy; it depends on the review-cost assumption. Recalculate it for a real operating environment.

## Calibration

- Raw RandomForest test Brier: 0.000400; Platt: **0.000378**
- Raw test ECE: 0.001149; Platt: **0.000213**
- Platt scaling chosen for final model because it preserved ranking; isotonic was compared but rejected because rare positives produce too few distinct probabilities.

## Uncertainty and temporal stability

- 1,000-resample stratified bootstrap test PR-AUC: **0.779**, 95% CI **[0.679, 0.876]**
- Bootstrap precision **0.830 [0.723, 0.930]**, recall **0.750 [0.635, 0.865]**, cost **$2,607 [$533, $5,588]**
- Paired bootstrap RandomForest − LightGBM PR-AUC: **+0.018**, 95% CI **[-0.005, +0.046]** → no clear winner
- 4-fold expanding-window rolling backtest mean test PR-AUC: RandomForest **0.7969 ± 0.0609**, LightGBM **0.7939 ± 0.0653**, RF wins **2/4** folds
- Validation-bootstrap threshold 95% interval: **[0.1715, 0.5669]** — threshold selection is unstable with only 56 validation frauds
- Exact sorted-cost threshold selection replaced the earlier coarse grid (threshold moved 0.1475 → 0.1715, validation cost $411.30 → $406.30)

See reports/RELIABILITY_REPORT.md for the full report.

## External validation

IEEE-CIS external validation: the frozen ULB model fails zero-shot (ROC-AUC 0.516, PR-AUC 0.040, flags none); Platt recalibration still flags all. Native CatBoost retrained on IEEE reaches validation PR-AUC 0.192 and test PR-AUC 0.179 on 3,083 frauds — far below ULB. The methodology transfers, the ULB model and absolute performance do not. See reports/IEEE_EXTERNAL_VALIDATION.md.

## Explainability

Top global SHAP features on 1,000 deterministic test rows: V12, V14, V4, V11, V10, V17, V16, V3, V7, V1. See reports/shap_top_features.json and reports/charts/shap_top_features.png.

SHAP explanations are associative, not causal. They must not be used as proof that a feature caused fraud.

## Drift monitoring

Train-vs-test PSI shows 8 high-drift features (threshold 0.25), including hour, hour_cos, hour_sin, V1, V3, V28, V11 and V25. This is expected with a short two-day chronological split and indicates a need for:

- regular recalibration
- rolling retraining
- monitoring score distribution and flagged rate
- reviewing precision at the alert budget
- the validation-selected 1% FPR threshold held on test at 0.916% FPR with 84.6% recall in this run, but that is not a guarantee under future shift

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
