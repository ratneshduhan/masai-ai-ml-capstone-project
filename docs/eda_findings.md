# EDA findings

Computed on the 4,000 unique orders; missing values are ignored.

## (a) Five-number summary

| column | min | Q1 | median | Q3 | max | skew |
|---|---|---|---|---|---|---|
| order_value_inr | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 | 12.59 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.06 |
| actual_delivery_min | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 2.6 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 | -0.14 |

Most skewed column: order_value_inr, because most orders are modest (median 311 INR) while a few very large ones (up to 8874 INR) stretch the right tail.

## (b) Outliers by the 1.5 x IQR rule

| column | lower fence | upper fence | outliers |
|---|---|---|---|
| order_value_inr | -31.0 | 705.0 | 410 |
| delivery_distance_km | -2.1 | 9.9 | 105 |
| actual_delivery_min | 9.0 | 89.0 | 105 |
| restaurant_rating | 2.65 | 5.45 | 12 |

## (c) Correlation with refund_requested

| column | correlation |
|---|---|
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1226 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0074 |
| order_value_inr | 0.0032 |

## (d) Refund rate (%)

| city_tier | refund rate % |
|---|---|
| Metro | 10.05 |
| Tier-2 | 13.1 |

| payment_mode | refund rate % |
|---|---|
| Card | 10.77 |
| Cash on Delivery | 12.1 |
| UPI | 10.06 |
| Wallet | 11.33 |

| weather | refund rate % |
|---|---|
| Clear | 9.72 |
| Rain | 14.68 |

## Summary

Actual delivery time has the strongest correlation with refunds (0.33), followed by restaurant rating (-0.12). Refunds are more frequent in rain (14.68% vs 9.72%) and in Tier-2 cities (13.1% vs 10.05%), while payment modes differ much less.
