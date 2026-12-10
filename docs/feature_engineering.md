# Feature Engineering Report

## 1. Overview

Feature engineering was performed on the cleaned orders dataset (`orders_clean.csv`) to create additional features that can help machine learning models identify patterns in customer orders and delivery performance.

The input dataset was cleaned and validated before feature engineering.

- Input dataset: `orders_clean.csv`
- Input shape: 4,000 rows × 22 columns
- Output dataset: `orders_features.csv`
- Output shape: 4,000 rows × 40 columns

## 2. Newly Created Features

| Feature | Description | Purpose |
|---|---|---|
| `order_month` | Extracted month from order_date | Identify monthly ordering patterns |
| `order_dayofweek` | Extracted weekday (Monday = 0, Sunday = 6) | Analyse ordering patterns by weekday |
| `is_weekend` | True for Saturday and Sunday | Compare weekend and weekday orders |
| `delay_min` | Actual delivery time − promised ETA | Measure delivery delay |
| `delay_ratio` | Delay divided by promised ETA | Measure delay relative to promised time |
| `value_per_item` | Order value divided by item count | Understand average item value |
| `distance_band` | Groups delivery distances into Near, Medium and Far | Analyse orders by delivery distance |
| `membership_level_code` | Basic = 0, Silver = 1, Gold = 2 | Represent membership levels numerically |

**delay_min can be negative when an order arrives earlier than promised.

## 3. One-Hot Encoding

Four categorical columns were converted into numerical columns using Pandas `pd.get_dummies()`.

The following columns were encoded:

| Original Column | Number of Encoded Columns |
|---|---:|
| `city_tier` | 2 |
| `cuisine_category` | 6 |
| `payment_mode` | 4 |
| `weather` | 2 |
| **Total** | **14** |

One-hot encoding creates separate binary columns for each category, using 0 and 1 to represent the absence or presence of a category.

A total of 14 encoded columns replaced the original four categorical columns. This makes categorical information suitable for machine learning algorithms.

## 4. Final Dataset Validation

The feature-engineered dataset was validated to ensure data quality and consistency.

| Validation Check | Result |
|---|---:|
| Total rows | 4,000 |
| Total columns | 40 |
| Missing values | 0 |
| Duplicate order IDs | 0 |
| Distance band categories | 3 |
| One-hot encoded columns | 14 |

All 4,000 orders were retained during feature engineering.

No missing values or duplicate order IDs were found in the final dataset.

The final dataset was saved as `data/processed/orders_features.csv`.

## 5. Scaling

Numerical feature scaling was not performed during feature engineering.

Scaling will be handled during model training. The scaler will be fitted only on the training data to prevent data leakage from the test set.