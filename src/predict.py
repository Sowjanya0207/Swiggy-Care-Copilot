import joblib
import pandas as pd

# Load the trained XGBoost model

model_bundle = joblib.load("models/model_v2.pkl")

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]
threshold = model_bundle["threshold"]

print("Refund prediction model loaded successfully!")


def predict_refund_risk(input_data):

    # Convert input data into a DataFrame
    input_df = pd.DataFrame([input_data])

    # Ensure all 36 training features are present
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Predict refund probability
    refund_probability = model.predict_proba(input_df)[:, 1][0]

    # Apply the selected threshold
    prediction = 1 if refund_probability >= threshold else 0

    # Assign risk category
    risk_category = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "refund_probability": round(float(refund_probability), 4),
        "prediction": prediction,
        "risk_category": risk_category
    }


if __name__ == "__main__":

    # Load one actual order from the processed dataset
    orders = pd.read_csv("data/processed/orders_model.csv")

    # Select the first order
    sample_order = orders.iloc[0]

    # Remove the target column
    sample_order = sample_order.drop("refund_requested")

    # Make prediction
    result = predict_refund_risk(sample_order.to_dict())

    print("\nRefund Risk Prediction")
    print("----------------------")
    print("Refund Probability:", result["refund_probability"])
    print("Prediction:", result["prediction"])
    print("Risk Category:", result["risk_category"])