# IEEE-CIS external validation

**Question:** Does the ULB-trained fraud pipeline transfer to another real dataset with more than 1,000 fraud test cases?

**Short answer:** The frozen ULB model does **not** transport. Recalibration fixes its probabilities but not its ranking. Retraining the same pipeline on IEEE-CIS recovers signal, but performance is far below ULB. This is a valuable negative external-validation result.

## Dataset and protocol

- Source: public Hugging Face mirror aliceczr/ieee-fraud-detection, train_transaction.csv
- File SHA-256: 3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642
- Rows: **590,540**; frauds: **20,663** (**3.499%**)
- Time span: ~182 days
- Shared schema: TransactionDT → Time, TransactionAmt → Amount, IEEE V1–V28 → V1–V28
- Chronological split, no shuffle: 413,378 train / 88,581 validation / **88,581 test**
- Test frauds: **3,083** (more than 1,000, unlike ULB's 52)
- Missing V1–V28: 26.4% of cells. Frozen zero-shot uses ULB training medians; native models use IEEE training medians (no leakage).

## 1. Frozen ULB model — zero-shot on IEEE-CIS

| Metric | Value |
| --- | ---: |
| PR-AUC | **0.0402** (prevalence 0.0348) |
| ROC-AUC | **0.5156** |
| Recall at ULB threshold 0.1715 | **0.0%** |
| Precision | 0.0% |
| Flagged | 0 |
| Missed frauds | 3,083 / 3,083 |
| Cost (USD) | **469,608.52** = approve-all |
| Brier | 0.034788 |
| ECE | 0.034587 |
| Log loss | 0.4999 |

**Interpretation:** the frozen model is essentially random on IEEE-CIS. The shared column names are not the same feature space: ULB V1–V28 are PCA components; IEEE V1–V28 are Vesta engineered features. The ULB threshold flags nothing on the new distribution. **Do not claim cross-dataset validity for the ULB model.**

## 2. Frozen ULB model — Platt recalibration on IEEE validation only

| Metric | Value |
| --- | ---: |
| PR-AUC | 0.0402 (unchanged: calibration does not change ranking) |
| ROC-AUC | 0.5156 |
| Recalibrated threshold | 0.033816 |
| Recall | 100% |
| FPR | 100% |
| Flagged | 88,581 / 88,581 |
| Cost (USD) | 442,905.00 |
| Brier | 0.03359 |
| ECE | 0.000533 |

**Interpretation:** Platt scaling makes the probabilities calibrated, but the ranking is still useless; the cost-optimal threshold flags every transaction. Calibration cannot rescue a failed feature transfer.

## 3. Dataset-native retrain — same pipeline, same three candidates

Same 33-feature shared schema, same feature engineering (amount_log1p, hour sin/cos), same chronological protocol, Platt calibration on validation, exact validation cost threshold, one test evaluation.

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Threshold | Precision | Recall | FPR | Test cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RandomForest balanced | 0.1629 | 0.1746 | 0.7648 | 0.03483 | 8.14% | 65.20% | 26.5% | $272,341.82 |
| LightGBM balanced | 0.1880 | 0.1859 | 0.7756 | 0.03618 | 8.29% | 67.66% | 27.0% | $266,426.05 |
| **CatBoost balanced** | **0.1918** | **0.1792** | **0.7798** | **0.04676** | **9.36%** | **62.34%** | **21.8%** | **$265,143.91** |

CatBoost is selected by validation PR-AUC (0.1918). Test PR-AUC 0.1792 is **5.15× prevalence** but far below ULB test PR-AUC 0.7794. Native CatBoost flags 20,542 of 88,581 transactions and saves about **43.5%** versus approve-all on the test cost assumption.

Test calibration for native CatBoost: Brier 0.030949, ECE 0.003316, log loss 0.130015.

**Interpretation:** the methodology transfers — chronological validation, calibration, cost threshold and model comparison still produce a useful ranking. The ULB-trained model and its absolute performance do not transfer. IEEE-CIS is a harder, higher-prevalence dataset and we only used the 33 shared numeric features (no identity, card, email, C/D/M/V columns beyond V1–V28).

## What drives IEEE predictions? SHAP

Top mean absolute SHAP for native CatBoost on 1,000 deterministic test rows:

**V10, V11, V15, amount_log1p, Amount, V16, hour_sin, V12, V13, V19**

Compare ULB top features: V12, V14, V4, V11, V10, V17, V16, V3, V7, V1. Some V columns overlap, but Amount-derived and time features are much more important in IEEE.

![IEEE external model comparison](charts/ieee_external_model_comparison.png)

![IEEE external PR curve](charts/ieee_external_pr_curve.png)

![IEEE SHAP](charts/ieee_external_shap.png)

## Conclusions

1. **Frozen ULB model external validation fails** — near-random ROC-AUC 0.516 and PR-AUC 0.040.
2. **Recalibration is insufficient** — probabilities become calibrated, ranking remains useless, threshold flags all.
3. **Native retraining works** — CatBoost validation PR-AUC 0.192, test PR-AUC 0.179, ROC-AUC 0.780 on 3,083 frauds.
4. **Performance is dataset-dependent** — do not generalise ULB metrics to other fraud datasets.
5. **Next work** would add richer IEEE features (card, email, identity, C/D/M, more V columns) and a proper feature-availability contract before claiming production transferability.

Full metrics: reports/ieee_external_validation.json. Reproduce with scripts/download_ieee.py and scripts/ieee_external_validation.py.
