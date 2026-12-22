# Reliability report

How sure are we? This report adds uncertainty quantification and rolling-origin validation to the frozen fraud test results.

## Bootstrap protocol

- 1,000 stratified bootstrap resamples of the chronological test set
- All 52 frauds and 42,670 legitimate transactions are represented in every resample (sample within class with replacement)
- 95% percentile confidence intervals
- Paired comparisons reuse the same resampled rows for every model
- Threshold CI re-optimises the cost threshold on 1,000 stratified validation bootstraps (never on test)

## Winner uncertainty · RandomForest on test

| Metric | Estimate | Bootstrap mean | Bootstrap std | 95% CI |
| --- | ---: | ---: | ---: | --- |
| PR-AUC | **0.779** | 0.7816 | 0.0513 | [0.679, 0.876] |
| Precision | **0.830** | 0.8332 | 0.0520 | [0.723, 0.930] |
| Recall | **0.750** | 0.7517 | 0.0571 | [0.635, 0.865] |
| F1 | **0.788** | 0.7888 | 0.0433 | [0.700, 0.869] |
| Cost (USD) | **2,607.40** | 2592.5417 | 1316.9754 | [533.47, 5,587.77] |
| Flagged rate | **0.110%** | 0.0011 | 0.0001 | [0.091%, 0.129%] |

The cost CI is wide because a bootstrap resample can miss a high-value fraud transaction. That is real uncertainty, not a bug.

### Threshold and flagged-rate uncertainty

- Chosen validation threshold: **0.1715**
- Validation-bootstrap threshold 95% interval: **[0.1715, 0.5669]**
- Bootstrap threshold mean ± std: 0.2269 ± 0.1030
- Test flagged-rate 95% CI: **[0.091%, 0.129%]**

The threshold interval is wide and discrete because the validation set has only 56 frauds; threshold selection is one of the least stable parts of the system. Re-select/calibrate thresholds per window rather than treating 0.1715 as universal.

## Is RandomForest actually better than LightGBM?

Paired bootstrap on the same resampled test rows: PR-AUC difference **RandomForest − LightGBM = +0.0180**, 95% CI **[-0.0051, +0.0456]**, RandomForest higher in **92.0%** of resamples.

The CI crosses zero, so **no: the data do not establish that RandomForest is reliably better than LightGBM** on this single test split. It is a reasonable point-estimate winner, not a decisive one.

| Competitor | RF − model PR-AUC | 95% CI | Bootstrap probability RF higher |
| --- | ---: | --- | ---: |
| LightGBM | +0.0180 | [-0.0051, +0.0456] | 92.0% |
| CatBoost | +0.0218 | [+0.0016, +0.0457] | 98.9% |
| ExtraTrees | +0.0100 | [-0.0083, +0.0312] | 84.9% |
| LDA | +0.0276 | [+0.0003, +0.0624] | 97.8% |
| XGBoost | +0.0164 | [-0.0037, +0.0391] | 92.7% |

These are exploratory paired bootstrap probabilities, not multiple-comparison-corrected p-values.

## Bootstrap PR-AUC intervals for every model

| Model | Test PR-AUC | 95% CI | Bootstrap std |
| --- | ---: | --- | ---: |
| RandomForest | **0.779** | [0.671, 0.885] | 0.054 |
| ExtraTrees | **0.770** | [0.658, 0.878] | 0.056 |
| XGBoost | **0.763** | [0.652, 0.871] | 0.056 |
| LightGBM | **0.761** | [0.651, 0.870] | 0.056 |
| CatBoost | **0.757** | [0.644, 0.868] | 0.057 |
| LDA | **0.751** | [0.640, 0.862] | 0.057 |
| HistGB | **0.718** | [0.590, 0.833] | 0.061 |
| Logistic | **0.715** | [0.582, 0.848] | 0.070 |
| SGD Logistic | **0.646** | [0.517, 0.780] | 0.066 |
| DecisionTree | **0.431** | [0.311, 0.572] | 0.063 |
| GaussianNB | **0.056** | [0.040, 0.075] | 0.009 |

## Rolling-origin backtest · all 11 models

Expanding-window time-series validation: 8 equal chronological blocks. Fold i trains on blocks 0..2+i, validates on block 3+i, and tests on block 4+i. Models and hyperparameters are identical to the main bake-off.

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

RandomForest − LightGBM fold differences: [-0.00791, -0.00402, 0.00506, 0.01872] → mean **+0.0030**, RandomForest wins **2/4** folds.

**Conclusion:** RandomForest is the point-estimate winner on the original test split, but rolling-origin results put it essentially in a tie with LightGBM. Report both and do not claim a clear winner. The safe production choice would be to keep both as candidates, monitor both, or prefer the cheaper/more stable option after cost sensitivity analysis.

## Graphs

![Bootstrap PR-AUC confidence intervals](charts/bootstrap_ci_pr_auc.png)

![RandomForest metric confidence intervals](charts/bootstrap_winner_metrics.png)

![Rolling-origin mean PR-AUC](charts/rolling_backtest_pr_auc.png)

![Rolling-origin fold heatmap](charts/rolling_backtest_heatmap.png)

## Reproduce

~~~powershell
python scripts/reliability.py
python scripts/rolling_backtest.py
python scripts/reliability_report.py
~~~
