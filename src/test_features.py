import pandas as pd
from src.features import build_features

df = pd.read_csv(
    "data/processed/orders_clean.csv",
    parse_dates=["order_date"]
)

df = build_features(df)

print("Final shape:", df.shape)

print("\nDistance band counts:")
print(df["distance_band"].value_counts(dropna=False))

print("\nMembership mapping:")
print(df[["membership_level", "membership_level_code"]].head(10))

#verification onehot encoding
print("\nOne-hot encoded columns:")
print([col for col in df.columns if
       col.startswith(("city_tier_", "cuisine_category_", "payment_mode_", "weather_"))])

print(df[["customer_id", "order_id", "refund_requested"]].head())

#saving the file
df.to_csv("data/processed/orders_features.csv", index=False)

#verification
print("\nFINAL VALIDATION")

print("Shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate order IDs:")
print(df["order_id"].duplicated().sum())

print("\nData types of new features:")
print(df[[
    "order_month",
    "order_dayofweek",
    "is_weekend",
    "delay_min",
    "delay_ratio",
    "value_per_item",
    "distance_band",
    "membership_level_code"
]].dtypes)
