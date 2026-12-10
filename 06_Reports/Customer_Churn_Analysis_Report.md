# Customer Churn Analysis Project Report

## 1. Project Overview
This project analyzes customer churn in a telecommunications company using Python, SQL, Power BI, and Machine Learning.

The main objective is to identify customers who are likely to leave the company and understand the factors associated with customer churn.

## 2. Dataset Description
- Dataset: Telco Customer Churn
- Total Records: 7,043 customers
- Total Columns: 21
- Target Variable: Churn
- Target Classes: Yes and No

## 3. Data Cleaning
Data cleaning was performed using Python and Pandas.

Tasks completed:
- Checked missing values.
- Converted TotalCharges into numeric format.
- Removed duplicate records, where applicable.
- Checked data types.
- Saved a separate cleaned dataset.

## 4. Exploratory Data Analysis
EDA was performed to understand customer behavior and churn patterns.

Key findings:
- Overall churn rate: 26.54%.
- Month-to-month contract churn rate: 42.71%.
- One-year contract churn rate: 11.27%.
- Two-year contract churn rate: 2.83%.
- Fiber optic internet churn rate: 41.89%.
- Electronic check payment churn rate: 45.29%.

## 5. SQL Analysis
MySQL was used to analyze customer churn, contracts, payment methods, internet services, and customer tenure.

## 6. Power BI Dashboard
An interactive dashboard was created with:
- KPI cards
- Customer Churn Distribution
- Churn by Gender
- Churn by Payment Method
- Churn by Tenure Group
- Churn by Contract Type
- Churn by Internet Service
- Churn by Monthly Charges

## 7. Machine Learning
Three classification algorithms were trained:

1. Decision Tree
2. Logistic Regression
3. Random Forest

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 74.02% | 50.69% | 78.88% | 61.72% | 82.84% |
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.16% |
| Random Forest | 77.00% | 55.90% | 63.37% | 59.40% | 82.25% |

### Selected Model
Decision Tree was selected because it achieved the highest F1-score of 61.72%.

## 8. Model Evaluation
The confusion matrix for the selected model:

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 748 | 287 |
| Churn | 79 | 295 |

## 9. Feature Importance
The feature importance analysis identified factors such as streaming movie subscription, online security, and phone service among the model's influential features.

## 10. Business Recommendations
- Offer special plans to month-to-month customers.
- Improve customer retention during the first year.
- Review customer concerns related to fiber optic services.
- Investigate dissatisfaction among electronic check users.
- Use churn-risk predictions to prioritize retention campaigns.

## 11. Conclusion
This project demonstrates how Python, SQL, Power BI, and Machine Learning can be combined to analyze customer churn.

The analysis identifies customer groups with higher churn rates and builds predictive models that can support customer retention strategies.

## 12. Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- MySQL
- Power BI
- VS Code
