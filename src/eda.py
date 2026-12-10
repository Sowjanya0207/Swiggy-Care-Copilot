from src.data import read_orders

df = read_orders("data/raw/orders.csv")

columns = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating"
]
#five-point summary
summary = df[columns].describe().loc[["min", "25%", "50%", "75%", "max"]]

print("\nFIVE-NUMBER SUMMARY")
print(summary)

#identify most sweked column
most_skewed = df[columns].skew().abs().idxmax()

print("\nMOST SKEWED COLUMN")
print(most_skewed)

#count outliers
for column in columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    outlier = df[(df[column] < lower_bound) | (df[column] > upper_bound)]

    print("Column:", column, "| Number of outliers:", len(outlier))

# CORRELATION WITH REFUND REQUESTED
numeric_columns = df.select_dtypes(include="number")#only numeric values
correlations = numeric_columns.corr()
correlations = correlations["refund_requested"].drop("refund_requested")
sorted_correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print("\nCORRELATION WITH REFUND REQUESTED")
print(sorted_correlations)

print(df.groupby("city_tier")["refund_requested"].mean() * 100)
print(df.groupby("payment_mode")["refund_requested"].mean() * 100)
print(df.groupby("weather")["refund_requested"].mean() * 100)

#Data cleaning
from src.data import read_orders, clean_orders
import pandas as pd
df = read_orders("data/raw/orders.csv")

print("Before cleaning:", df.shape)

df = clean_orders(df)

print("After cleaning:", df.shape)

print(df["order_date"].head())

print(df["order_date"].dtype) 

print(df[["restaurant_rating", "customer_age"]].median())
print(df.isnull().sum())
print(df["is_high_value_order"].value_counts())
print(df["is_high_value_order"].dtype)

print("Shape:", df.shape)

print("Missing values:", df.isnull().sum().sum())

print("Duplicate order IDs:", df["order_id"].duplicated().sum())

#saving the file in processed/orders_clean.csv
df.to_csv("data/processed/orders_clean.csv", index=False)

