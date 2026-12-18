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
from sklearn.inspection import permutation_importance
import pandas as pd

import joblib
from sklearn.dummy import DummyClassifier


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


    # Threshold and Business Cost Analysis

    thresholds = [0.2, 0.3, 0.4, 0.5]

    FP_COST = 15
    FN_COST = 120

    print("\nThreshold and Business Cost Analysis")

    for threshold in thresholds:

        y_pred_threshold = (
            y_prob_best_xgb >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred_threshold
        ).ravel()

        precision = precision_score(
            y_test,
            y_pred_threshold,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred_threshold,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred_threshold,
            zero_division=0
        )

        total_cost = (
            fp * FP_COST + fn * FN_COST
        )

        print(f"\nThreshold: {threshold}")
        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)
        print("Total Business Cost: ₹", total_cost)


     # Logistic Regression Regularisation
     # L1 Regularisation
     
    l1_model = LogisticRegression(
    l1_ratio=1.0,
    solver="saga",
    alpha=1.0,
    max_iter=3000,
    random_state=42)
    
    l1_model.fit(X_train_scaled, y_train)
    
    # L2 Regularisation
    
    l2_model = LogisticRegression(
    l1_ratio=0.0,
    solver="lbfgs",
    alpha=1.0,
    max_iter=3000,
    random_state=42)
    
    l2_model.fit(X_train_scaled, y_train)
    
    # Compare coefficients
    
    l1_coefficients = pd.Series(
    l1_model.coef_[0], index=X_train.columns)
    
    l2_coefficients = pd.Series(
    l2_model.coef_[0], index=X_train.columns)
    
    print("\nL1 Regularisation")
    print("Number of zero coefficients:", (l1_coefficients == 0).sum())
    print("Features removed by L1:",
      l1_coefficients[l1_coefficients == 0].index.tolist())
      
    print("\nL2 Regularisation")
    print("Number of zero coefficients:", (l2_coefficients == 0).sum())


    # Random Forest Feature Importance

    rf_importance = pd.Series(
        best_rf.feature_importances_,
        index=X_train.columns).sort_values(ascending=False)

    print("\nRandom Forest Feature Importance")
    print(rf_importance.head(15))


    # Permutation Importance

    permutation_result = permutation_importance(
        best_rf,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    permutation_importance_scores = pd.Series(
        permutation_result.importances_mean,
        index=X_test.columns
    ).sort_values(ascending=False)

    print("\nPermutation Importance")
    print(permutation_importance_scores.head(15))


    # Fairness Analysis: Metro vs Tier-2

    y_pred_fairness = (y_prob_best_xgb >= 0.2).astype(int)

    city_groups = X_test["city_tier_Tier-2"]

    print("\nFairness Analysis: Metro vs Tier-2")

    for group_value, group_name in [(0, "Metro"), (1, "Tier-2")]:

        group_mask = city_groups == group_value

        actual = y_test[group_mask]
        predicted = y_pred_fairness[group_mask]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        recall = tp / (tp + fn) if (tp + fn) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0

        print(f"\n{group_name}")
        print("Total Orders:", len(actual))
        print("True Positives:", tp)
        print("False Positives:", fp)
        print("False Negatives:", fn)
        print("True Negatives:", tn)
        print("Recall:", round(recall, 4))
        print("Precision:", round(precision, 4))
        print("False Positive Rate:", round(fpr, 4))
    
    # Save Baseline Model
    baseline_model = DummyClassifier(strategy="most_frequent")
    baseline_model.fit(X_train, y_train)
    joblib.dump(baseline_model, "models/model_v1.pkl")
    print("\nBaseline model saved successfully!")


    # Save Tuned XGBoost Model

    model_v2 = {
        "model": best_xgb,
        "feature_columns": X_train.columns.tolist(),
        "threshold": 0.2,
        "model_name": "Tuned XGBoost",
        "cv_roc_auc": random_search.best_score_,
        "test_roc_auc": roc_auc_score(y_test, y_prob_best_xgb)
    }

    joblib.dump(model_v2, "models/model_v2.pkl")

    print("\nTuned XGBoost model saved successfully!")


if __name__ == "__main__":
    train_models()