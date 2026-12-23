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

## Decision threshold

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost INR |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 649 | 66 | 46 | 39 | 0.3714 | 0.4588 | 0.4105 | 6510 |
| 0.3 | 693 | 22 | 57 | 28 | 0.56 | 0.3294 | 0.4148 | 7170 |
| 0.4 | 710 | 5 | 63 | 22 | 0.8148 | 0.2588 | 0.3929 | 7635 |
| 0.5 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | 8055 |

Cheapest threshold: 0.2 (INR 6510). It is recorded as RISK_THRESHOLD.

Limitation: this threshold was chosen on the test set, so its cost is optimistic.

## Regularization and interpretation

| penalty | solver | C | zero coefficients |
|---|---|---|---|
| L2 | lbfgs | 0.1 | 0 |
| L1 | liblinear | 0.1 | 24 |

Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2.

Tuned random forest out-of-bag accuracy: 0.9044.

| feature | impurity importance | permutation mean | permutation std |
|---|---|---|---|
| delay_min | 0.2585 | 0.0321 | 0.0138 |
| delay_ratio | 0.2424 | 0.0402 | 0.0166 |
| actual_delivery_min | 0.1992 | 0.0155 | 0.0085 |
| restaurant_rating | 0.0466 | 0.0201 | 0.0072 |
| order_hour | 0.0322 | -0.0029 | 0.0047 |
| delivery_distance_km | 0.0272 | -0.0031 | 0.0036 |
| promised_eta_min | 0.0257 | -0.0021 | 0.0024 |
| value_per_item | 0.0229 | 0.0006 | 0.0024 |
| avg_order_value_inr | 0.0205 | -0.0008 | 0.0022 |
| customer_tenure_days | 0.0183 | 0.0001 | 0.0012 |

Delay and rating features make business sense, because late or poorly rated orders are the ones customers tend to complain about. Features with little permutation importance are less trustworthy even if their impurity importance is high.

No clear signal (permutation mean within two standard deviations of zero): actual_delivery_min, order_hour, delivery_distance_km, promised_eta_min, value_per_item, avg_order_value_inr, customer_tenure_days.

## Fairness check

| city_tier | test orders | positives | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.112 | 0.4328 | 0.4085 |
| Tier-2 | 166 | 18 | 0.2048 | 0.5556 | 0.2941 |

- share predicted risky: gap 0.0928, acceptable (at most 0.10).
- recall: gap 0.1227, not acceptable (above 0.10).
- precision: gap 0.1143, not acceptable (above 0.10).

Mitigation if a gap is not acceptable: collect more Tier-2 orders and set a threshold per tier on a separate validation set, then check recall again.

These gaps are indicative only, because Tier-2 has few positive test orders.
