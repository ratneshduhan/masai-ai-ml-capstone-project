# Data audit

Raw shape: 4080 rows, 21 columns. Fully duplicated rows: 80.

## Columns

| column | dtype | missing |
|---|---|---|
| order_id | object | 0 |
| customer_id | object | 0 |
| order_date | object | 0 |
| order_hour | int64 | 0 |
| city | object | 0 |
| city_tier | object | 0 |
| cuisine_category | object | 0 |
| membership_level | object | 0 |
| payment_mode | object | 0 |
| weather | object | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## Numeric summary

| statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 3911.0 | 3885.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 |
| mean | 17.28 | 3.59 | 397.34 | 4.13 | 36.51 | 50.96 | 4.08 | 40.8 | 557.57 | 10.91 | 370.72 | 0.11 |
| std | 3.78 | 1.58 | 370.4 | 2.37 | 9.92 | 18.84 | 0.49 | 13.89 | 293.42 | 5.78 | 184.17 | 0.31 |
| min | 10.0 | 1.0 | 95.0 | 0.4 | 15.0 | 13.0 | 2.5 | 18.0 | 3.0 | 1.0 | 156.0 | 0.0 |
| 25% | 14.0 | 2.0 | 244.75 | 2.4 | 29.0 | 39.0 | 3.7 | 28.0 | 417.75 | 5.0 | 262.0 | 0.0 |
| 50% | 18.0 | 3.0 | 312.0 | 3.7 | 35.0 | 49.0 | 4.1 | 41.0 | 588.0 | 13.0 | 298.5 | 0.0 |
| 75% | 20.0 | 5.0 | 430.0 | 5.4 | 42.0 | 59.0 | 4.4 | 53.0 | 755.0 | 15.0 | 355.0 | 0.0 |
| max | 23.0 | 9.0 | 8874.0 | 14.0 | 80.0 | 290.0 | 5.0 | 65.0 | 1309.0 | 22.0 | 963.0 | 1.0 |

## Cleaning choices
- Exact duplicate rows are removed, keeping the first, so no order is counted twice.
- order_date is parsed with the explicit format %d-%m-%Y so day and month are not swapped.
- restaurant_rating is filled with the median (4.1). Ratings are bounded, and the median is not pulled by extreme values.
- customer_age is filled with the median (41.0), a typical age that is robust to skew.
- 410 orders are flagged is_high_value_order by the IQR rule. Deleting them would be wrong: most are plausible large orders, and removing them would bias the data against customers who place big orders.
- Cleaned shape: 4000 rows, 22 columns.

## Feature choices
- distance_band edges (km): 0, 2, 4, 7, 10, infinity (very_short, short, medium, long, very_long). Each band includes its upper edge.
- membership_level_code maps Basic=0, Silver=1, Gold=2. An alphabetical encoding would give Basic=0, Gold=1, Silver=2. That puts Gold below Silver and breaks the real order.
- Features are not scaled here. The scaler is fitted later on the training part only, so test-set statistics do not leak into the model. Cleaning and segmentation statistics are computed on all rows by design, which is a known simplification.
