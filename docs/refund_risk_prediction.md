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