from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score
    )
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
import pandas as pd


def train_models():

    # Load the order-level dataset with customer segments
    df = pd.read_csv("data/processed/orders_model.csv")

    print("Dataset Shape:", df.shape)

    print("\nRefund Distribution:")
    print(df["refund_requested"].value_counts())

    print("\nRefund Percentage:")
    print(df["refund_requested"].value_counts(normalize=True) * 100)


    
    # Separate target from input features
    y = df["refund_requested"]

    # Remove target and identifier columns
    X = df.drop(columns=["refund_requested", "customer_id", "order_id"])

    # One-hot encode customer segments
    X = pd.get_dummies(X, columns=["segment"], dtype=int)

    # Keep only numerical and boolean features
    X = X.select_dtypes(include=["number", "bool"])

    # Split data into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining Data Shape:", X_train.shape)
    print("Testing Data Shape:", X_test.shape)

    print("\nTraining Refund Distribution:")
    print(y_train.value_counts())

    print("\nTesting Refund Distribution:")
    print(y_test.value_counts())


    # Baseline: predict no refund for every order
    y_pred_baseline = [0] * len(y_test)

    baseline_accuracy = accuracy_score(y_test, y_pred_baseline)

    print("\nBaseline Model Results")
    print("Accuracy:", baseline_accuracy)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_baseline))


    # Standardise features using training data only
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression
    logistic_model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    logistic_model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred_logistic = logistic_model.predict(X_test_scaled)
    y_prob_logistic = logistic_model.predict_proba(X_test_scaled)[:, 1]

    # Evaluation
    print("\nLogistic Regression Results")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_logistic))

    print("Precision:", precision_score(y_test, y_pred_logistic))
    print("Recall:", recall_score(y_test, y_pred_logistic))
    print("F1 Score:", f1_score(y_test, y_pred_logistic))
    print("ROC AUC:", roc_auc_score(y_test, y_prob_logistic))

    #Random Forest
    
    rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    oob_score=True,
    class_weight="balanced")

    rf_model.fit(X_train, y_train)
    
    # Predictions
    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    print("\nRandom Forest Results")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_rf))
    print("Precision:", precision_score(y_test, y_pred_rf))
    print("Recall:", recall_score(y_test, y_pred_rf))
    print("F1 Score:", f1_score(y_test, y_pred_rf))
    print("ROC AUC:", roc_auc_score(y_test, y_prob_rf))
    print("OOB Score:", rf_model.oob_score_)

    #XGBoost

    # XGBoost Model
    xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    eval_metric="logloss")
    xgb_model.fit(X_train, y_train)
    
    # Predictions
    y_pred_xgb = xgb_model.predict(X_test)
    y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

    # Evaluation
    print("\nXGBoost Results")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_xgb))
    print("Precision:", precision_score(y_test, y_pred_xgb))
    print("Recall:", recall_score(y_test, y_pred_xgb))
    print("F1 Score:", f1_score(y_test, y_pred_xgb))
    print("ROC AUC:", roc_auc_score(y_test, y_prob_xgb))

    # 5-Fold Stratified Cross-Validation
    
    cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42)
    
    models = {
    "Logistic Regression": Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        eval_metric="logloss"
    )}
    print("\n5-Fold Cross-Validation Results")
    for name, model in models.items():
        scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc")
        print(f"\n{name}")
        print("Fold Scores:", scores)
        print("Mean ROC AUC:", scores.mean())
        print("Standard Deviation:", scores.std())
    
    
    # Random Forest Hyperparameter Tuning
    rf = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    class_weight="balanced")
    
    param_grid = {
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
    }
    
    grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1)
    
    grid_search.fit(X_train, y_train)
    
    print("\nRandom Forest Grid Search Results")
    print("Best Parameters:", grid_search.best_params_)
    print("Best CV ROC AUC:", grid_search.best_score_)
    print("Total Combinations:", len(grid_search.cv_results_["params"]))

    # Evaluate Tuned Random Forest
    best_rf = grid_search.best_estimator_
    y_pred_best_rf = best_rf.predict(X_test)
    y_prob_best_rf = best_rf.predict_proba(X_test)[:, 1]
    
    print("\nTuned Random Forest Test Results")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best_rf))
    
    print("Precision:", precision_score(y_test, y_pred_best_rf))
    print("Recall:", recall_score(y_test, y_pred_best_rf))
    print("F1 Score:", f1_score(y_test, y_pred_best_rf))
    print("ROC AUC:", roc_auc_score(y_test, y_prob_best_rf))

    # XGBoost Hyperparameter Tuning
    
    xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss")
    
    param_dist = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0]
    }
    
    random_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_dist,
    n_iter=15,
    cv=cv,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=1)
    
    random_search.fit(X_train, y_train)
    
    print("\nXGBoost Randomized Search Results")
    print("Best Parameters:", random_search.best_params_)
    print("Best CV ROC AUC:", random_search.best_score_)
    print("Total Combinations Tested:", len(random_search.cv_results_["params"]))

    # Evaluate Tuned XGBoost
    
    best_xgb = random_search.best_estimator_
    y_pred_best_xgb = best_xgb.predict(X_test)
    y_prob_best_xgb = best_xgb.predict_proba(X_test)[:, 1]
    
    print("\nTuned XGBoost Test Results")
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best_xgb))
    
    print("Precision:", precision_score(y_test, y_pred_best_xgb))
    print("Recall:", recall_score(y_test, y_pred_best_xgb))
    print("F1 Score:", f1_score(y_test, y_pred_best_xgb))
    print("ROC AUC:", roc_auc_score(y_test, y_prob_best_xgb))


if __name__ == "__main__":
    train_models()