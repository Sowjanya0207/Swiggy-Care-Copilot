from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
import joblib

#segment_check
def create_customer_segments():
    df=pd.read_csv("data/processed/orders_features.csv")
    print("Dataset Shape:",df.shape)
    print("Unique Customers:",df["customer_id"].nunique())
    print("\n Required columns:")
    print(df[[
        "customer_id",
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]].head())

    customer_df = df[
        [
            "customer_id",
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days"
        ]
         ].drop_duplicates(subset="customer_id")

    print("\nCustomer-level dataset shape:", customer_df.shape)
    print(customer_df.head())

    #Standardization
    features = customer_df[
        [
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days"
        ]
    ]

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    print("\nStandardised data:")
    print(scaled_features[:5])

    # Test different numbers of clusters
    for k in range(2, 7):
        kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10)
        labels = kmeans.fit_predict(scaled_features)
        inertia = kmeans.inertia_
        silhouette = silhouette_score(scaled_features,labels)
        print(
        f"K={k}, Inertia={inertia:.2f}, "
        f"Silhouette={silhouette:.4f}")
    
    # Final K-Means model
    final_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10)
    customer_df["segment"] = final_kmeans.fit_predict(
    scaled_features)
    print("\nCustomer segment counts:")
    print(customer_df["segment"].value_counts().sort_index())

    # Save scaler and K-Means model
    joblib.dump(
    {
        "scaler": scaler,
        "kmeans": final_kmeans
    },
    "models/segmenter.pkl")
    print("\nSegmentation model saved successfully!")

    # Create customer segment table
    customer_segments = customer_df[
    ["customer_id", "segment"]].copy()

    #saving file
    customer_segments.to_csv(
    "data/processed/customer_segments.csv",
    index=False)
    print("\nCustomer segments saved successfully!")



    # Attach customer segments to original order data
    orders_model = df.merge(
    customer_segments,
    on="customer_id",
    how="left")
    
    #saving the file
    orders_model.to_csv(
    "data/processed/orders_model.csv",
    index=False)
    print("\nOrders model dataset saved successfully!")


    # Customer-level segment profile
    customer_profile = customer_df.groupby("segment").agg(
    customer_count=("customer_id", "nunique"),
    avg_orders=("orders_last_90d", "mean"),
    avg_order_value=("avg_order_value_inr", "mean"),
    avg_tenure=("customer_tenure_days", "mean"))
    
    # Order-level refund rate
    refund_profile = orders_model.groupby("segment")[
    "refund_requested"].mean() * 100
    customer_profile["refund_rate"] = refund_profile
    print("\nCUSTOMER SEGMENT PROFILE:")
    print(customer_profile.round(2))



if __name__ == "__main__":
    create_customer_segments()

