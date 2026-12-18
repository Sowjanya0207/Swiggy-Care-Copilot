import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# Load tickets
tickets = pd.read_csv("data/raw/tickets.csv")

X = tickets["ticket_text"]
y = tickets["category"]

# Same test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load Logistic Regression model
model = joblib.load("models/ticket_tfidf_v1.pkl")

# Predict
predictions = model.predict(X_test)

# Find incorrect predictions
errors = pd.DataFrame({
    "ticket_text": X_test.values,
    "actual": y_test.values,
    "predicted": predictions
})

errors = errors[errors["actual"] != errors["predicted"]]

print("Logistic Regression errors:", len(errors))

print("\nMisclassified tickets:")
print(errors.to_string(index=False))