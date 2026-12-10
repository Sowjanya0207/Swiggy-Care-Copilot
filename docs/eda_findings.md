# Exploratory Data Analysis (EDA) Findings

## 1. Five-Number Summary

The five-number summary was calculated for the following numerical columns:

- order_value_inr
- delivery_distance_km
- actual_delivery_min
- restaurant_rating

| Statistic | Order Value (INR) | Delivery Distance (km) | Actual Delivery (min) | Restaurant Rating |
|---|---:|---:|---:|---:|
| Minimum | 95.00 | 0.40 | 13.00 | 2.50 |
| Q1 (25%) | 244.75 | 2.40 | 39.00 | 3.70 |
| Median (50%) | 312.00 | 3.70 | 49.00 | 4.10 |
| Q3 (75%) | 430.00 | 5.40 | 59.00 | 4.40 |
| Maximum | 8874.00 | 14.00 | 290.00 | 5.00 |

## 2. Skewness Analysis

Among the four numerical columns examined, `order_value_inr` has the highest absolute skewness.

The maximum order value of ₹8,874 is considerably higher than the median of ₹312, suggesting a right-skewed distribution caused partly by unusually high-value orders.

## 3. IQR Outlier Analysis

Outliers were identified using the Interquartile Range (IQR) method.

| Column | Number of Outliers |
|---|---:|
| order_value_inr | 421 |
| delivery_distance_km | 106 |
| actual_delivery_min | 108 |
| restaurant_rating | 13 |

Outliers were identified for analysis and will not automatically be removed from the dataset.

## 4. Correlation with Refund Requests

Correlation was calculated between `refund_requested` and all other numerical columns.

| Numerical Column | Correlation |
|---|---:|
| actual_delivery_min | 0.334324 |
| restaurant_rating | -0.120365 |
| order_hour | 0.076916 |
| items_count | 0.051157 |
| orders_last_90d | -0.033670 |
| avg_order_value_inr | 0.033371 |
| delivery_distance_km | 0.019707 |
| promised_eta_min | 0.017014 |
| customer_tenure_days | -0.015389 |
| customer_age | -0.006183 |
| order_value_inr | 0.000405 |

### Key Observations

1. Actual delivery time has the strongest positive correlation with refund requests (0.334324).
2. Restaurant rating has a negative correlation (-0.120365), suggesting lower ratings tend to be associated with more refund requests.
3. Order value has almost zero linear correlation with refund requests (0.000405).

Correlation indicates association and does not establish causation.

## 5. Refund Rates by Category

Refund rates were calculated by grouping orders into different categories and calculating the mean of the binary `refund_requested` column.

### 5.1 Refund Rate by City Tier

| City Tier | Refund Rate |
|---|---:|
| Metro | 10.06% |
| Tier-2 | 13.13% |

**Observation:** Tier-2 cities have a higher refund request rate than Metro cities.

### 5.2 Refund Rate by Payment Mode

| Payment Mode | Refund Rate |
|---|---:|
| Card | 10.95% |
| Cash on Delivery | 12.07% |
| UPI | 10.01% |
| Wallet | 11.48% |

**Observation:** Cash on Delivery has the highest refund request rate, while UPI has the lowest.

### 5.3 Refund Rate by Weather

| Weather | Refund Rate |
|---|---:|
| Clear | 9.79% |
| Rain | 14.47% |

**Observation:** Orders during rainy weather have a higher refund request rate than orders during clear weather.

These are descriptive observations from the dataset. They do not establish that these categories directly cause refund requests.