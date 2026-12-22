# Rolling-origin backtest

Expanding-window time-series validation: 8 chronological blocks; fold i trains on blocks 0..2+i, validates on 3+i and tests on 4+i.

| Rank | Model | Mean test PR-AUC | Std | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | RandomForest | **0.7969** | ±0.0609 | 0.8212 | 0.7511 | 0.8716 | 0.7435 |
| 2 | LightGBM | **0.7939** | ±0.0653 | 0.8291 | 0.7551 | 0.8666 | 0.7248 |
| 3 | XGBoost | **0.7799** | ±0.0619 | 0.8117 | 0.7327 | 0.8514 | 0.7239 |
| 4 | LDA | **0.7795** | ±0.0863 | 0.8520 | 0.7063 | 0.8566 | 0.7033 |
| 5 | ExtraTrees | **0.7778** | ±0.0817 | 0.8327 | 0.6787 | 0.8555 | 0.7442 |
| 6 | CatBoost | **0.7766** | ±0.0701 | 0.8187 | 0.7168 | 0.8533 | 0.7174 |
| 7 | HistGB | **0.7410** | ±0.0823 | 0.7712 | 0.7297 | 0.8292 | 0.6338 |
| 8 | Logistic | **0.7064** | ±0.0862 | 0.6874 | 0.6414 | 0.8325 | 0.6642 |
| 9 | DecisionTree | **0.5458** | ±0.0703 | 0.5863 | 0.4423 | 0.5927 | 0.5621 |
| 10 | SGD Logistic | **0.4273** | ±0.1767 | 0.5623 | 0.5823 | 0.2137 | 0.3510 |
| 11 | GaussianNB | **0.0726** | ±0.0518 | 0.1487 | 0.0354 | 0.0608 | 0.0454 |

RandomForest minus LightGBM fold differences: [-0.00791, -0.00402, 0.00506, 0.01872] → mean +0.0030, RF wins 2/4 folds.

Fold counts and timing are in rolling_backtest.json.
