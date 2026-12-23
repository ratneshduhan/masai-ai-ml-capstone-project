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

## Baselines

Always predicting 'no refund' gives test accuracy 0.8938.

Accuracy is a poor measure here because a model that never finds a single refund still scores highly on this imbalanced target. Precision, recall, F1 and ROC AUC show how well the refund orders themselves are identified.

Logistic regression confusion matrix (test set):

|  | predicted no refund | predicted refund |
|---|---|---|
| actual no refund | 713 | 2 |
| actual refund | 67 | 18 |

| precision | recall | F1 | ROC AUC |
|---|---|---|---|
| 0.9 | 0.2118 | 0.3429 | 0.7901 |

## Model comparison

| model | precision | recall | F1 | test ROC AUC | CV AUC mean | CV AUC std |
|---|---|---|---|---|---|---|
| Logistic regression | 0.9 | 0.2118 | 0.3429 | 0.7901 | 0.7636 | 0.0245 |
| Random forest | 0.9412 | 0.1882 | 0.3137 | 0.7181 | 0.7377 | 0.0231 |
| XGBoost | 0.8333 | 0.2353 | 0.367 | 0.7607 | 0.7599 | 0.0246 |

- Logistic regression: training ROC AUC 0.7867, cross-validated 0.7636, gap 0.0230. This does not suggest serious overfitting.
- Random forest: training ROC AUC 1.0000, cross-validated 0.7377, gap 0.2623. This suggests overfitting.
- XGBoost: training ROC AUC 0.8993, cross-validated 0.7599, gap 0.1394. This suggests overfitting.

A gap above 0.05 is treated as a sign of overfitting.

## Tuning

Scoring metric: ROC AUC. It measures how well refund orders are ranked above the others without depending on a threshold, which is chosen separately by cost.

| model | combinations | best_params_ | CV AUC | precision | recall | F1 | test ROC AUC |
|---|---|---|---|---|---|---|---|
| Random forest | 9 | {'max_depth': 6, 'min_samples_leaf': 20} | 0.766 | 1.0 | 0.1765 | 0.3 | 0.7797 |
| XGBoost | 10 | {'subsample': 0.85, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.03} | 0.7767 | 0.9474 | 0.2118 | 0.3462 | 0.7928 |

Champion: tuned XGBoost, picked by cross-validated score, not test score.
