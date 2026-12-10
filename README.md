# Customer Churn Analysis

An end-to-end Data Analytics and Machine Learning project to analyze customer churn in the telecommunications industry.

## Project Overview

Customer churn occurs when customers stop using a company's services. This project analyzes customer behavior, identifies churn patterns, and builds machine learning models to predict customers who may leave.

## Objectives

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Perform data cleaning and exploratory data analysis.
- Build an interactive Power BI dashboard.
- Train and compare machine learning classification models.
- Provide business recommendations to improve customer retention.

## Dataset

- Dataset: Telco Customer Churn
- Records: 7,043 customers
- Features: 21 columns
- Target variable: Churn (Yes/No)

## Tools and Technologies

| Tool | Purpose |
|---|---|
| Python | Data analysis and machine learning |
| Pandas, NumPy | Data manipulation |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning |
| MySQL | SQL analysis |
| Power BI | Interactive dashboard |
| VS Code | Development environment |

## Project Workflow

1. Data collection
2. Data cleaning using Python
3. Exploratory Data Analysis (EDA)
4. SQL analysis using MySQL
5. Power BI dashboard development
6. Machine learning model training
7. Model evaluation and comparison
8. Business recommendations

## Key Findings

- Overall customer churn rate: 26.54%.
- Month-to-month contract churn rate: 42.71%.
- Two-year contract churn rate: 2.83%.
- Fiber optic internet churn rate: 41.89%.
- Electronic check payment churn rate: 45.29%.

## Machine Learning Models

Three classification models were trained and evaluated.

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 74.02% | 50.69% | 78.88% | 61.72% | 82.84% |
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.16% |
| Random Forest | 77.00% | 55.90% | 63.37% | 59.40% | 82.25% |

**Selected model:** Decision Tree, based on the highest F1-score of 61.72%.

## Project Structure

```text
Customer-Churn-Analysis/
├── 01_Datasets/
├── 02_Python/
├── 03_SQL/
├── 04_PowerBI/
├── 05_Visualization/
├── 06_Reports/
├── 07_Machine_Learning/
│   └── saved_models/
└── README.md
```

## Visualizations

The project includes:
- Overall churn distribution
- Churn by contract type
- Churn by internet service
- Churn by payment method
- Churn by monthly charges
- Churn by customer tenure
- Confusion matrix
- Feature importance

## Business Recommendations

- Offer retention plans to month-to-month customers.
- Improve customer experience during the first year.
- Investigate dissatisfaction among fiber optic users.
- Review payment-related customer concerns.
- Use churn-risk predictions to prioritize retention campaigns.

## Conclusion

This project demonstrates the use of Python, SQL, Power BI, and Machine Learning to understand customer churn and support data-driven business decisions.

## Author

**Saumya Shukla**

- GitHub: [Babymonster-coder](https://github.com/Babymonster-coder)
- LinkedIn: [Saumya Shukla](https://linkedin.com/in/saumya-shukla-690a75346)
