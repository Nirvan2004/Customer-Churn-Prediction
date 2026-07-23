# Telecom Customer Churn Prediction (Logistic Regression)

## Objective
The goal of this project is to build a binary classification model using **Logistic Regression** to predict customer churn for a telecommunications provider based on customer demographics, account characteristics, and service usage patterns. By accurately identifying customers who are likely to cancel their subscriptions, the company can proactively implement retention strategies to improve customer loyalty and minimize revenue loss.

## Dataset Link
- **Dataset Source**: [Kaggle - Telco Customer Churn Dataset (blastchar/telco-customer-churn)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- *Note: The dataset (`telco_churn.csv`) is excluded from this repository via `.gitignore` and can be downloaded directly from the Kaggle link above.*

## Libraries Used
- **Pandas**: Data loading, data manipulation, missing value handling, and one-hot encoding.
- **NumPy**: Data array operations and numeric computation.
- **Scikit-Learn**: Data splitting (`train_test_split`), feature scaling (`StandardScaler`), model training (`LogisticRegression`), and performance evaluation metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`).
- **Matplotlib**: Plotting and formatting visualizations.
- **Seaborn**: Heatmap visualization for the confusion matrix.

## Methodology
1. **Data Understanding**: Loaded the dataset (`telco_churn.csv`) containing 7,043 customer records and 21 features. Categorized variables into numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`), categorical features (`gender`, `Contract`, `InternetService`, etc.), and the target variable (`Churn`).
2. **Data Preprocessing**:
   - Converted `TotalCharges` from object string to numeric using `pd.to_numeric(..., errors='coerce')`, identifying 11 blank entries.
   - Handled missing values in `TotalCharges` using **median imputation** to preserve data integrity.
   - Encoded binary categorical features and multi-category features using one-hot encoding (`pd.get_dummies` with `drop_first=True`). Mapped `Churn` to binary labels (1 = Yes, 0 = No).
   - Removed uninformative `customerID` identifier.
   - Split dataset into 80% training and 20% testing sets using stratified sampling to account for class imbalance (`random_state=42`, `stratify=y`).
3. **Model Development**:
   - Standardized numerical features using `StandardScaler` to bring all features to a common scale suitable for Logistic Regression.
   - Built and trained a `LogisticRegression` model (`max_iter=1000`, `random_state=42`) on the scaled training features.
4. **Model Evaluation**: Evaluated test set predictions using Accuracy, Precision, Recall, F1-Score, and a visualized Confusion Matrix heatmap.

## Results
The Logistic Regression model evaluated on the 20% test dataset achieved the following performance metrics:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **80.70%** (0.8070) |
| **Precision** | **65.84%** (0.6584) |
| **Recall** | **56.68%** (0.5668) |
| **F1-Score** | **60.92%** (0.6092) |

### Confusion Matrix
- **True Negatives (No Churn correctly identified)**: 925
- **False Positives (Predicted Churn, actually No Churn)**: 110
- **False Negatives (Predicted No Churn, actually Churned)**: 162
- **True Positives (Churn correctly identified)**: 212

## Conclusion
In this project, a Logistic Regression model was built and evaluated to predict customer churn for a telecom company using demographic, account, and service usage data. Data preprocessing involved converting non-numeric `TotalCharges` values, median imputation, one-hot encoding categorical features, and feature scaling with `StandardScaler`. 

The Logistic Regression model achieved an overall **Accuracy of 80.70%**, **Precision of 65.84%**, **Recall of 56.68%**, and an **F1-Score of 0.6092**. Analysis of the model coefficients reveals that long customer tenure, two-year contract types, and online security add-ons are the most significant factors reducing customer churn. Conversely, subscription to fiber optic internet service and higher monthly charges are primary drivers increasing customer churn. 

**Model Limitation:** A key limitation of Logistic Regression is its underlying assumption of a linear decision boundary in log-odds space. Consequently, it cannot capture non-linear relationships or complex multi-feature interactions (such as the combined effect of tenure and contract length) without explicit manual feature engineering.
