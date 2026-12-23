# Modelling report

## Customer segments

| K | inertia | silhouette |
|---|---|---|
| 2 | 1473.6 | 0.5337 |
| 3 | 465.9 | 0.7 |
| 4 | 362.4 | 0.5825 |
| 5 | 305.3 | 0.577 |
| 6 | 260.4 | 0.4918 |

K=3 is chosen. It has the highest silhouette score (0.70), and inertia falls sharply from K=2 (1473.6) to K=3 (465.9) but only slowly after that.

## Segment profiles

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | refund rate % |
|---|---|---|---|---|---|---|
| 0 | New Occasionals | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal Frequents | 412 | 14.0 | 278.58 | 704.57 | 9.9 |
| 2 | Premium Spenders | 270 | 5.12 | 740.0 | 510.99 | 12.78 |

## Train/test split

| part | orders | no refund | refund | refund rate % |
|---|---|---|---|---|
| train | 3200 | 2858 | 342 | 10.69 |
| test | 800 | 715 | 85 | 10.62 |
