# No-hour feature ablation and rolling calibration

RandomForest only. Full features include hour, hour_sin and hour_cos; no-hour removes those three. Both use the same chronological split, same hyperparameters and the same 4-fold expanding-window protocol.

## Original chronological split

| Variant | Features | Test PR-AUC | Test ROC-AUC | Threshold | Test cost | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 33 | 0.7794 | 0.9523 | 0.1715 | USD 2,607.40 | 0.830 | 0.750 |
| no_hour | 30 | 0.7832 | 0.9433 | 0.1238 | USD 2,627.40 | 0.765 | 0.750 |

## Rolling-origin mean ± std

| Variant | Mean test PR-AUC | Std | Mean test cost | Std cost | Brier raw → calibrated | ECE raw → calibrated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 0.7969 | ±0.0609 | USD 3,511.25 | ±2,456.44 | 0.00051 → 0.00048 | 0.00178 → 0.00060 |
| no_hour | 0.7969 | ±0.0646 | USD 3,135.03 | ±2,148.00 | 0.00049 → 0.00050 | 0.00155 → 0.00069 |

## Per-fold calibration (full feature model)

| Fold | Chosen | Threshold | Brier raw → calibrated | ECE raw → calibrated | Test cost |
| ---: | --- | ---: | --- | --- | ---: |
| 1 | platt | 0.6724 | 0.00083 → 0.00081 | 0.00202 → 0.00118 | USD 7,190.14 |
| 2 | platt | 0.4187 | 0.00039 → 0.00033 | 0.00266 → 0.00053 | USD 2,479.28 |
| 3 | platt | 0.0064 | 0.00043 → 0.00042 | 0.00141 → 0.00038 | USD 2,188.60 |
| 4 | platt | 0.1452 | 0.00039 → 0.00037 | 0.00102 → 0.00031 | USD 2,186.98 |

## Drift interpretation

High-PSI features: full = 8 ['hour', 'hour_cos', 'hour_sin', 'V1', 'V3', 'V28', 'V11', 'V25']; no-hour = 5 ['V1', 'V3', 'V28', 'V11', 'V25']. Removing time-of-day features removes the largest PSI values but several PCA features still drift. See drift_report.json for PSI values.

## Charts

![Full vs no-hour ablation](charts/ablation_full_vs_nohour.png)

![Rolling calibration](charts/rolling_calibration_ablation.png)
