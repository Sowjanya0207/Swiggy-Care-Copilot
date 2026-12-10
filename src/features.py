import pandas as pd


def build_features(df):
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = df["order_dayofweek"] >= 5
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]
    
    df["distance_band"] = pd.cut(
    df["delivery_distance_km"],
    bins=[0, 3, 7, float("inf")],
    labels=["Near", "Medium", "Far"],
    include_lowest=True)
    
    #membership_level_code(basic,silver,gold)
    membership_mapping = {
    "Basic": 0,
    "Silver": 1,
    "Gold": 2}
    df["membership_level_code"] = df["membership_level"].map(membership_mapping)

    #one hot encoding (categorial data --> numerical)
    df = pd.get_dummies(
    df,
    columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
    dtype=int)
    return df