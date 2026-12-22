# Model comparison leaderboard

Chronological 70/15/15 split. Sorted by validation PR-AUC.

| Rank | Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Fit sec | Recall @1% FPR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | RandomForest | 0.8744 | 0.7794 | 0.9523 | 20.21 | 0.846 |
| 2 | CatBoost | 0.8679 | 0.7573 | 0.9745 | 7.85 | 0.808 |
| 3 | LightGBM | 0.8678 | 0.7614 | 0.9776 | 4.85 | 0.788 |
| 4 | ExtraTrees | 0.8582 | 0.7695 | 0.9679 | 4.20 | 0.808 |
| 5 | LDA | 0.8561 | 0.7509 | 0.9688 | 0.23 | 0.808 |
| 6 | XGBoost | 0.8460 | 0.7627 | 0.9773 | 3.76 | 0.827 |
| 7 | Logistic | 0.8431 | 0.7150 | 0.9768 | 0.46 | 0.808 |
| 8 | HistGB | 0.8374 | 0.7180 | 0.9733 | 19.44 | 0.827 |
| 9 | SGD Logistic | 0.6340 | 0.6461 | 0.9747 | 1.85 | 0.808 |
| 10 | DecisionTree | 0.5068 | 0.4308 | 0.8550 | 7.16 | 1.000 |
| 11 | GaussianNB | 0.0500 | 0.0558 | 0.9576 | 0.10 | 0.615 |

Winner is selected by validation PR-AUC only. See reports/training_metrics.json for full metrics.
Graphs: charts/model_comparison.png, charts/roc_curves_all_models.png, charts/pr_curves_all_models.png, charts/model_training_time.png, charts/model_recall_at_1pct_fpr.png
