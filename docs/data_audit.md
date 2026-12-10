# Data Audit Report

## 1. Dataset Overview

The original orders dataset was inspected to understand its
structure, data types, missing values, and duplicate records.

- Original dataset: `orders.csv`
- Original shape: 4,080 rows × 21 columns
- Final cleaned dataset: `orders_clean.csv`
- Final shape: 4,000 rows × 22 columns

## 2. Data Types

The cleaned dataset contains the following data types:

| Data Type | Columns |
|---|---|
| String (str) | order_id, customer_id, city, city_tier, cuisine_category, membership_level, payment_mode, weather |
| Integer (int64) | order_hour, items_count, order_value_inr, promised_eta_min, actual_delivery_min, customer_tenure_days, orders_last_90d, avg_order_value_inr, refund_requested |
| Float (float64) | delivery_distance_km, restaurant_rating, customer_age |
| Datetime (datetime64[us]) | order_date |
| Boolean (bool) | is_high_value_order |

The `order_date` column was converted from string to datetime format. The `is_high_value_order` column was added during data cleaning as a Boolean feature.

## 3. Missing Value Analysis

The original dataset contained missing values in two columns.

| Column | Missing Values |
|---|---:|
| restaurant_rating | 169 |
| customer_age | 195 |
| All other columns | 0 |
| **Total** | **364** |

**Handling Strategy:**

Missing values were handled using median imputation.

- `restaurant_rating`: Missing values were replaced with the median of 4.1.
- `customer_age`: Missing values were replaced with the median of 41.0.

The median was selected because it is less sensitive to extreme values than the mean.

After cleaning, the dataset contained zero missing values.

## 4. Duplicate Records

The original orders dataset contained 80 duplicate rows.

- Original number of rows: 4,080
- Duplicate rows identified: 80
- Duplicate handling: Exact duplicate rows were removed using Pandas `drop_duplicates()` method.
- Duplicate removal strategy: Kept the first occurrence and removed subsequent duplicates.
- Final number of rows: 4,000

No duplicate records remained after cleaning.

## 5. Data Cleaning Steps

The following data-cleaning operations were performed:

**1. Duplicate Removal**

- Removed 80 exact duplicate rows using `drop_duplicates()`.
- Kept the first occurrence of each duplicate record.

**2. Date Conversion**

- Converted `order_date` from string to datetime using the format `%d-%m-%Y`.
- This enables date-based operations such as extracting months and weekdays.

**3. Missing Value Imputation**

- Filled missing `restaurant_rating` values with the median (4.1).
- Filled missing `customer_age` values with the median (41.0).

**4. High-Value Order Identification**

- Used the Interquartile Range (IQR) method on `order_value_inr`.
- Calculated lower and upper boundaries using Q1, Q3 and IQR.
- Created a Boolean column named `is_high_value_order`.
- Flagged 410 orders as IQR outliers in the order_value_inr column.
- Retained all outlier records instead of deleting them.

## 6. Final Validation

The cleaned dataset was validated after completing all cleaning operations.

| Validation Check | Result |
|---|---:|
| Total rows | 4,000 |
| Total columns | 22 |
| Missing values | 0 |
| Duplicate order IDs | 0 |
| High-value orders flagged | 410 |

The cleaned dataset was saved as `data/processed/orders_clean.csv`.

All validation checks passed successfully.