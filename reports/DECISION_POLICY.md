# Decision policy stress test

## Cost sensitivity

| Review cost | Validation-optimal threshold | Test cost | Test recall | Test precision | Flagged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| USD 1 | 0.1470 | USD 2,420.40 | 0.750 | 0.812 | 48 |
| USD 2 | 0.1715 | USD 2,466.40 | 0.750 | 0.830 | 47 |
| USD 5 | 0.1715 | USD 2,607.40 | 0.750 | 0.830 | 47 |
| USD 10 | 0.1715 | USD 2,842.40 | 0.750 | 0.830 | 47 |
| USD 25 | 0.1715 | USD 3,547.40 | 0.750 | 0.830 | 47 |
| USD 50 | 0.1715 | USD 4,722.40 | 0.750 | 0.830 | 47 |

## Review capacity · alerts per 10,000 transactions

| Capacity | Threshold | Test recall | Test precision | Actual flagged rate |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.9083 | 0.462 | 1.000 | 0.0562% |
| 10 | 0.3660 | 0.731 | 0.950 | 0.0936% |
| 15 | 0.0519 | 0.750 | 0.591 | 0.1545% |
| 25 | 0.0265 | 0.788 | 0.432 | 0.2224% |
| 50 | 0.0131 | 0.827 | 0.219 | 0.4588% |
| 100 | 0.0064 | 0.846 | 0.115 | 0.8965% |
| 250 | 0.0026 | 0.885 | 0.041 | 2.6450% |
| 500 | 0.0011 | 0.904 | 0.019 | 5.9150% |

## Bootstrap-robust threshold candidates

| Policy | Threshold | Test cost | Test recall | Test precision | Flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| point_optimal | 0.1715 | USD 2,607.40 | 0.750 | 0.830 | 47 |
| bootstrap_mean | 0.2269 | USD 2,602.40 | 0.750 | 0.848 | 46 |
| bootstrap_median | 0.1715 | USD 2,607.40 | 0.750 | 0.830 | 47 |
| bootstrap_q75 | 0.2554 | USD 2,602.40 | 0.750 | 0.848 | 46 |
| bootstrap_upper_95 | 0.5669 | USD 3,101.92 | 0.673 | 0.972 | 36 |
| bootstrap_lower_95 | 0.1715 | USD 2,607.40 | 0.750 | 0.830 | 47 |

Validation-bootstrap threshold 95% interval: **[0.1715, 0.7409]** (2.5–97.5 percentile: 0.1715–0.5669).

The threshold is a policy choice, not a natural constant. Use the cost-sensitivity curve and review-capacity curve to pick it; bootstrap mean/upper candidates reduce threshold optimism at the cost of fewer alerts.

![Cost sensitivity](charts/decision_cost_sensitivity.png)

![Review capacity](charts/decision_review_capacity.png)
