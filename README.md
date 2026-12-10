# Customer Churn Analysis & Prediction System

An end-to-end Data Analytics, Machine Learning, and Web Application project that analyzes customer churn patterns and predicts customers who are likely to leave a telecommunications company.

## Project Overview

Customer churn occurs when customers stop using a company's products or services.

This project uses the Telco Customer Churn dataset to understand customer behavior, identify factors associated with churn, build machine learning classification models, and develop an interactive Streamlit application for customer churn prediction.

The project combines data analysis, SQL, Power BI, machine learning, and web application development into one complete workflow.

## Project Objectives

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Perform data cleaning and exploratory data analysis.
- Analyze customer data using SQL.
- Develop an interactive Power BI dashboard.
- Train and compare machine learning classification models.
- Build a web application for single and batch customer predictions.
- Support data-driven customer retention decisions.

## Dataset

- Dataset: Telco Customer Churn
- Records: 7,043 customers
- Features: 21 columns
- Target variable: Churn (Yes/No)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data analysis and application development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning |
| Joblib | Saving and loading ML models |
| MySQL | SQL analysis |
| Power BI | Interactive dashboard |
| Streamlit | Prediction web application |
| VS Code | Development environment |

## Project Workflow

1. Data collection
2. Data cleaning using Python
3. Exploratory Data Analysis (EDA)
4. SQL analysis using MySQL
5. Power BI dashboard development
6. Machine learning model training
7. Model evaluation and comparison
8. Saving the selected model
9. Streamlit application development
10. Single and batch customer churn prediction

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

The saved model is used by the Streamlit application for making predictions.

## Customer Churn Prediction Web Application

An interactive web application was developed using Streamlit and the trained machine learning model.

### Application Features

- **Single Customer Prediction:** Enter customer information and predict churn.
- **Batch Prediction:** Upload a CSV file to predict churn for multiple customers.
- **Prediction Results:** View predicted churn outcomes.
- **Download Results:** Download batch prediction results as a CSV file.
- **Clear / Reset:** Clear the current session and start a new prediction round.

### Machine Learning Model Location

The trained model is stored at:

`07_Machine_Learning/saved_models/best_churn_model.pkl`

The application loads the saved model using Joblib.

## Project Structure

```text
customer_churn_app/
│
├── 01_Datasets/
├── 02_Python/
├── 03_SQL/
├── 04_PowerBI/
├── 05_Visualization/
├── 06_Reports/
│
├── 07_Machine_Learning/
│   └── saved_models/
│       └── best_churn_model.pkl
│
├── app.py
├── app_backup.py
├── requirements.txt
├── README.md
├── .gitignore
└── venv/
```

## How to Run the Application

### 1. Clone the Repository

```bash
git clone https://github.com/Babymonster-coder/Customer_churn_app.git
```

### 2. Open the Project Folder

```bash
cd customer_churn_app
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** The trained model file must be present at the specified model path for predictions to work. Batch CSV files must contain the expected customer input columns.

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

This project demonstrates an end-to-end application of Data Analytics and Machine Learning.

It combines Python, SQL, Power BI, Scikit-learn, and Streamlit to analyze customer behavior, identify churn patterns, and develop an interactive customer churn prediction system.

## Author

**Saumya Shukla**

- GitHub: [Babymonster-coder](https://github.com/Babymonster-coder)
- LinkedIn: [Saumya Shukla](https://linkedin.com/in/saumya-shukla-690a75346)
