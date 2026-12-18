# Part B: Refund Risk Prediction

## 1. Objective

The objective of this task is to develop machine learning models that predict whether a Swiggy order is likely to result in a refund request.

This helps the customer care team identify potentially problematic orders and take preventive action.

The target variable is `refund_requested`:
- `0` – No refund requested.
- `1` – Refund requested.

## 2. Dataset Overview

The modelling dataset was created by combining order features with customer segmentation results.

**Dataset shape:** 4,000 rows × 41 columns.

### Refund distribution

| Refund Requested | Number of Orders | Percentage |
|---|---:|---:|
| No (0) | 3,573 | 89.325% |
| Yes (1) | 427 | 10.675% |
| **Total** | **4,000** | **100%** |

The dataset is imbalanced because only approximately 10.7% of orders resulted in refund requests.

## 3. Train-Test Split

The dataset was divided into training and testing sets using an 80:20 ratio.

The following settings were used:
- Test size: 20%
- Random state: 42
- Stratification: `refund_requested`

Stratification ensures that both datasets maintain approximately the same refund distribution.

The `customer_id`, `order_id`, and target variable were excluded from the input features. The customer segment was one-hot encoded.

| Dataset | Rows | Features |
|---|---:|---:|
| Training | 3,200 | 36 |
| Testing | 800 | 36 |

### Class distribution

| Dataset | No Refund (0) | Refund (1) |
|---|---:|---:|
| Training | 2,858 | 342 |
| Testing | 715 | 85 |

## 4. Baseline Model

A simple baseline model was created that predicts **no refund for every order**.

Results:

- Accuracy: 89.375%
- Confusion matrix:

| | Predicted No Refund | Predicted Refund |
|---|---:|---:|
| Actual No Refund | 715 | 0 |
| Actual Refund | 85 | 0 |

Although the accuracy is high, the model fails to identify even one refund case.

This demonstrates why accuracy alone is not a reliable evaluation metric for an imbalanced dataset.

## 5. Logistic Regression

Logistic Regression was implemented as the first machine learning model.

StandardScaler was used to standardise numerical features. The scaler was fitted only on the training data and then applied to the testing data to prevent data leakage.

### Results

| Metric | Score |
|---|---:|
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1 Score | 0.3429 |
| ROC AUC | 0.7901 |

### Confusion Matrix

| | Predicted No Refund | Predicted Refund |
|---|---:|---:|
| Actual No Refund | 713 | 2 |
| Actual Refund | 67 | 18 |

The model identifies only 18 of the 85 actual refund cases at the default probability threshold of 0.5.

It has high precision but relatively low recall.

## 6. Random Forest Classifier

Random Forest was implemented to capture more complex relationships between the input features.

The model used:
- 200 decision trees
- Random state: 42
- Class weight: Balanced
- Out-of-bag evaluation enabled

### Results

| Metric | Score |
|---|---:|
| Precision | 0.5952 |
| Recall | 0.2941 |
| F1 Score | 0.3937 |
| ROC AUC | 0.7654 |
| OOB Score | 0.8884 |

### Confusion Matrix

| | Predicted No Refund | Predicted Refund |
|---|---:|---:|
| Actual No Refund | 698 | 17 |
| Actual Refund | 60 | 25 |

Random Forest identifies more refund cases than Logistic Regression at the default threshold.

The OOB score should be interpreted cautiously because the initial model produced a warning that some samples did not have OOB predictions.

## 7. XGBoost Classifier

XGBoost was implemented as a gradient boosting model.

Initial parameters included:
- Number of estimators: 200
- Learning rate: 0.05
- Maximum depth: 4
- Random state: 42
- Evaluation metric: Log Loss

### Results

| Metric | Score |
|---|---:|
| Precision | 0.8000 |
| Recall | 0.2353 |
| F1 Score | 0.3636 |
| ROC AUC | 0.7445 |

### Confusion Matrix

| | Predicted No Refund | Predicted Refund |
|---|---:|---:|
| Actual No Refund | 710 | 5 |
| Actual Refund | 65 | 20 |

XGBoost achieved high precision but missed many actual refund cases at the default threshold.

## 8. Cross-Validation

Five-fold Stratified Cross-Validation was performed on the training dataset.

ROC AUC was selected as the evaluation metric because it measures the model's ability to distinguish between refund and non-refund orders across different classification thresholds.

| Model | Mean ROC AUC | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.7636 | 0.0245 |
| Random Forest | 0.7432 | 0.0193 |
| XGBoost | 0.7477 | 0.0249 |

Logistic Regression achieved the highest mean cross-validation ROC AUC among the three initial models.

The relatively small standard deviations indicate that the results were reasonably consistent across the five folds.

## 9. Hyperparameter Tuning

Hyperparameter tuning was performed to improve model performance.

### 9.1 Random Forest – GridSearchCV

GridSearchCV was used with the following parameter combinations:

| Parameter | Values |
|---|---|
| max_depth | None, 10, 20 |
| min_samples_split | 2, 5, 10 |
| min_samples_leaf | 1, 2, 4 |

Total combinations: 27

With five-fold cross-validation, a total of 135 model fits were performed.

**Best parameters:**

```python
{
    'max_depth': 10,
    'min_samples_leaf': 4,
    'min_samples_split': 10
}
```

Best CV ROC AUC: **0.7628**

#### Tuned Random Forest – Test Results

| Metric | Score |
|---|---:|
| Precision | 0.3151 |
| Recall | 0.5412 |
| F1 Score | 0.3983 |
| ROC AUC | 0.7740 |

Confusion matrix:

| | Predicted No Refund | Predicted Refund |
|---|---:|---:|
| Actual No Refund | 615 | 100 |
| Actual Refund | 39 | 46 |

The tuned Random Forest identifies 46 actual refund cases compared with 25 identified by the original Random Forest.

However, it also produces more false positives.

### 9.2 XGBoost – RandomizedSearchCV

RandomizedSearchCV was used to explore different combinations of XGBoost hyperparameters.

The search considered:
- `n_estimators`: 100, 200, 300, 400
- `max_depth`: 3, 4, 5, 6
- `learning_rate`: 0.01, 0.05, 0.1, 0.2
- `subsample`: 0.7, 0.8, 0.9, 1.0
- `colsample_bytree`: 0.7, 0.8, 0.9, 1.0

Settings:
- Number of random combinations: 15
- Cross-validation folds: 5
- Total model fits: 75
- Random state: 42
- Scoring metric: ROC AUC

**Best parameters:**

```python
{
    'subsample': 0.8,
    'n_estimators': 400,
    'max_depth': 3,
    'learning_rate': 0.01,
    'colsample_bytree': 0.9
}
```

Best CV ROC AUC: **0.7706**

#### Tuned XGBoost – Test Results

| Metric | Score |
|---|---:|
| Precision | 0.9474 |
| Recall | 0.2118 |
| F1 Score | 0.3462 |
| ROC AUC | 0.7856 |

Confusion matrix:

| | Predicted No Refund | Predicted Refund |
|---|---:|---:|
| Actual No Refund | 714 | 1 |
| Actual Refund | 67 | 18 |

The tuned XGBoost model achieves very high precision but continues to have low recall at the default threshold.

## 10. Model Comparison

The following table compares the initial models and the tuned models.

| Model | CV ROC AUC | Test ROC AUC | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7636 | 0.7901 | 0.9000 | 0.2118 | 0.3429 |
| Tuned Random Forest | 0.7628 | 0.7740 | 0.3151 | 0.5412 | 0.3983 |
| Tuned XGBoost | **0.7706** | 0.7856 | 0.9474 | 0.2118 | 0.3462 |

### Observations

- Logistic Regression achieved the highest test ROC AUC among these models.
- Tuned Random Forest achieved the highest recall and F1 score.
- Tuned XGBoost achieved the highest cross-validation ROC AUC.
- Tuned XGBoost also achieved the highest precision.

### Conclusion

Based on the cross-validation ROC AUC, tuned XGBoost is the current leading candidate for the champion model.

However, model selection must also consider the business cost of false positives and false negatives. Therefore, the final champion model and classification threshold will be confirmed after the threshold and cost analysis.

## 11. Threshold and Business Cost Analysis

The tuned XGBoost model was evaluated using different classification thresholds to understand their impact on refund detection and business costs.

The business costs were defined as:

- False Positive (FP): ₹15
- False Negative (FN): ₹120

A missed refund request was assigned a higher cost because failing to identify a genuine refund request could negatively affect customer satisfaction.

### 11.1 Threshold Comparison

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 Score | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 650 | 65 | 45 | 40 | 0.3810 | 0.4706 | 0.4211 | ₹6,375 |
| 0.3 | 692 | 23 | 57 | 28 | 0.5490 | 0.3294 | 0.4118 | ₹7,185 |
| 0.4 | 708 | 7 | 63 | 22 | 0.7586 | 0.2588 | 0.3860 | ₹7,665 |
| 0.5 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | ₹8,055 |

### 11.2 Selected Threshold

A threshold of 0.2 produced the lowest estimated business cost among the four tested thresholds.

At this threshold:

- 40 actual refund requests were correctly identified.
- 45 actual refund requests were missed.
- 65 non-refund orders were incorrectly flagged.
- Total estimated business cost was ₹6,375.

Therefore, a threshold of 0.2 was selected for the initial business-risk prediction strategy.

The lower threshold improves recall compared with the default threshold of 0.5, helping identify more potentially risky orders.

**Limitation:** The threshold was selected using test-set results. This may produce an optimistic cost estimate. In a production workflow, threshold selection should be performed using validation data, followed by evaluation on an untouched test set.

## 12. Logistic Regression Regularisation

L1 and L2 regularisation techniques were evaluated to understand their impact on Logistic Regression coefficients.

Regularisation helps control model complexity and reduce overfitting.

### 12.1 L1 Regularisation

L1 regularisation can reduce some feature coefficients exactly to zero.

Results:

- Total features: 36
- Zero coefficients: 8
- Remaining non-zero coefficients: 28

Features removed by L1:

1. delivery_distance_km
2. promised_eta_min
3. value_per_item
4. cuisine_category_North Indian
5. payment_mode_Card
6. payment_mode_Wallet
7. segment_1
8. segment_2

This demonstrates how L1 regularisation can perform automatic feature selection.

### 12.2 L2 Regularisation

L2 regularisation reduces coefficient magnitudes but generally does not make them exactly zero.

Results:

- Total features: 36
- Zero coefficients: 0
- Remaining non-zero coefficients: 36

### 12.3 L1 vs L2 Comparison

| Characteristic | L1 | L2 |
|---|---|---|
| Shrinks coefficients | Yes | Yes |
| Can produce zero coefficients | Yes | Generally no |
| Performs feature selection | Yes | No |
| Helps control overfitting | Yes | Yes |

L1 removed eight features, while L2 retained all 36 features with adjusted coefficient magnitudes.

These experiments demonstrate the different approaches used by regularisation techniques to control model complexity.

## 13. Feature Importance Analysis

Two techniques were used to understand which features contribute to refund risk predictions.

### 13.1 Random Forest Feature Importance

The top 15 features according to Random Forest impurity-based importance were examined.

Top five features:

| Feature | Importance |
|---|---:|
| delay_min | 0.161532 |
| delay_ratio | 0.161211 |
| actual_delivery_min | 0.112493 |
| restaurant_rating | 0.069654 |
| value_per_item | 0.046459 |

Delivery delay-related features received the highest importance scores.

### 13.2 Permutation Importance

Permutation importance was calculated using:

- Test dataset
- ROC AUC scoring
- 10 repetitions
- Random state: 42

Top five features:

| Feature | Importance |
|---|---:|
| delay_ratio | 0.038435 |
| delay_min | 0.030458 |
| restaurant_rating | 0.027390 |
| actual_delivery_min | 0.009494 |
| orders_last_90d | 0.005919 |

### 13.3 Business Interpretation

Both methods identified delivery delays and restaurant ratings as important indicators of refund risk.

Permutation importance showed that delay_ratio, delay_min, and restaurant_rating had the greatest impact on predictive performance when their values were shuffled.

The rankings differ because the two techniques measure feature importance differently.

The results suggest that improving delivery reliability and restaurant service quality could help reduce refund requests.

Feature importance indicates predictive usefulness; it does not establish causation.

## 14. Fairness Analysis: Metro vs Tier-2 Cities

Fairness analysis was performed to evaluate whether the tuned XGBoost refund risk model behaves differently across Metro and Tier-2 city groups.

The selected classification threshold of 0.2 was used for both groups.

### 14.1 Performance Comparison

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Total Orders | 634 | 166 |
| True Positives | 30 | 10 |
| False Positives | 41 | 24 |
| False Negatives | 37 | 8 |
| True Negatives | 526 | 124 |
| Recall | 0.4478 | 0.5556 |
| Precision | 0.4225 | 0.2941 |
| False Positive Rate | 0.0723 | 0.1622 |

### 14.2 Observations

**Recall:** The model achieved higher recall for Tier-2 customers (55.56%) compared with Metro customers (44.78%). This means it identified a larger proportion of actual refund requests in the Tier-2 group.

**Precision:** Metro customers had higher precision (42.25%) compared with Tier-2 customers (29.41%). Therefore, predictions flagged as high risk were less likely to represent actual refund requests in Tier-2 cities.

**False Positive Rate:** The Tier-2 group had a higher false positive rate (16.22%) compared with Metro (7.23%). This indicates that the model incorrectly flagged a larger proportion of non-refund orders in Tier-2 cities.

### 14.3 Business Interpretation

The model identifies a higher proportion of actual refund requests in Tier-2 cities but also produces more false alarms.

This could result in additional manual reviews for Tier-2 customers.

The difference in performance should be monitored before deploying the model in a real-world environment.

### 14.4 Limitations

The test dataset contains 634 Metro orders and only 166 Tier-2 orders. Furthermore, the Tier-2 group contains only 18 actual refund requests.

Therefore, the observed differences should be interpreted cautiously. More representative data and further evaluation are required before drawing conclusions about model fairness.

The analysis highlights the importance of evaluating machine learning models across different customer groups rather than relying only on overall performance.


## 15. Model Saving and Model Registry

After completing model training and evaluation, we saved the trained models using Joblib.

### Saved Model Files

| File | Description |
|---|---|
| `models/model_v1.pkl` | Baseline model using DummyClassifier |
| `models/model_v2.pkl` | Tuned XGBoost refund prediction model |
| `models/segmenter.pkl` | Trained K-Means customer segmentation model |
| `models/model_registry.json` | Registry containing model versions and performance information |

The tuned XGBoost model was saved along with:
- Trained model object.
- Training feature names.
- Selected prediction threshold (0.2).
- Cross-validation ROC AUC.
- Test ROC AUC.
- Model name.

### Model Registry

A model registry was created to maintain information about different model versions.

The registry identifies:
- Version 1 as the baseline model.
- Version 2 as the tuned XGBoost model.
- Version 2 as the current champion model.

This makes it easier to track, compare and manage future model versions.

## 16. Refund Prediction Pipeline

A prediction pipeline was implemented in `src/predict.py`.

The purpose of this file is to use the saved XGBoost model to predict refund risk for an order.

### Implementation Steps

1. Load the saved XGBoost model using Joblib.
2. Retrieve the feature columns and prediction threshold.
3. Accept order details as input.
4. Convert the input into a Pandas DataFrame.
5. Align the input features with the 36 features used during training.
6. Predict the probability of a refund using `predict_proba()`.
7. Apply the selected threshold of 0.2.
8. Return the refund probability, prediction and risk category.

### Prediction Logic

- Probability greater than or equal to 0.2: High Risk.
- Probability below 0.2: Low Risk.

### Prediction Test

The prediction pipeline was tested using an actual order from `orders_model.csv`.

Sample output:

| Metric | Result |
|---|---|
| Refund Probability | 0.2686 (26.86%) |
| Prediction | 1 |
| Risk Category | High Risk |
| Selected Threshold | 0.20 |

Since the predicted refund probability (26.86%) was higher than the selected threshold (20%), the order was classified as High Risk.

### Prediction Pipeline File

`src/predict.py`

The pipeline successfully loaded the saved model and generated a refund risk prediction.

**Note:** The current test uses an already processed order containing the required model features. Raw order details will require the appropriate preprocessing and feature engineering before prediction.

## 17. Part B Project Files

The following files were created or updated during Part B.

### Source Code

| File | Purpose |
|---|---|
| `src/segments.py` | Customer segmentation using K-Means |
| `src/train.py` | Refund risk model training, evaluation and saving |
| `src/test_models.py` | Verification of saved models |
| `src/predict.py` | Refund risk prediction pipeline |

### Processed Data

| File | Purpose |
|---|---|
| `data/processed/customer_segments.csv` | Customer segment assignments |
| `data/processed/orders_model.csv` | Model-ready order dataset with customer segments |

### Saved Models

| File | Purpose |
|---|---|
| `models/segmenter.pkl` | Customer segmentation model |
| `models/model_v1.pkl` | Baseline refund prediction model |
| `models/model_v2.pkl` | Tuned XGBoost model |
| `models/model_registry.json` | Model version registry |

### Documentation

| File | Purpose |
|---|---|
| `docs/customer_segments.md` | Customer segmentation analysis |
| `docs/refund_risk_prediction.md` | Refund prediction methodology, evaluation and results |

## 18. Part B Conclusion

Part B successfully implemented customer segmentation and refund risk prediction.

K-Means clustering was used to identify three customer segments. Multiple classification algorithms were evaluated, followed by cross-validation and hyperparameter tuning.

Tuned XGBoost was selected as the champion model based on its highest cross-validation ROC AUC among the evaluated tuned models.

A business-cost analysis identified 0.2 as the preferred threshold among the four thresholds tested.

The trained models were saved, a model registry was created, and the prediction pipeline was successfully tested.

The implementation provides a foundation for integrating refund risk predictions into the Swiggy Care Copilot application.