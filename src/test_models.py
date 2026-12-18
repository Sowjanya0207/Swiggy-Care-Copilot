import joblib

# Load Baseline Model
baseline_model = joblib.load("models/model_v1.pkl")

# Load Tuned XGBoost Model
model_v2 = joblib.load("models/model_v2.pkl")

print("Baseline Model Loaded:", type(baseline_model))

print("Tuned Model Loaded:", type(model_v2["model"]))

print("Model Name:", model_v2["model_name"])

print("Prediction Threshold:", model_v2["threshold"])

print("CV ROC AUC:", model_v2["cv_roc_auc"])

print("Test ROC AUC:", model_v2["test_roc_auc"])