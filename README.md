# Customer Churn Analysis & Prediction System

An end-to-end Data Analytics, Machine Learning, and MLOps project that analyzes customer churn patterns, predicts customers likely to leave a telecommunications company, and deploys a prediction API to the cloud.

## Project Overview

Customer churn occurs when customers stop using a company's products or services.

This project uses the Telco Customer Churn dataset to understand customer behavior, identify factors associated with churn, build machine learning classification models, and develop interactive prediction applications.

The project combines Python, SQL, Power BI, Machine Learning, Streamlit, FastAPI, Docker, MLflow, and data drift monitoring into one complete workflow.

## Project Objectives

- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Perform data cleaning and exploratory data analysis.
- Analyze customer data using SQL.
- Develop an interactive Power BI dashboard.
- Train and compare machine learning classification models.
- Build an interactive application for single and batch predictions.
- Develop a REST API for customer churn prediction.
- Track machine learning experiments using MLflow.
- Containerize the API using Docker.
- Deploy the prediction API to Render.
- Monitor statistical data drift.

## Dataset

- Dataset: Telco Customer Churn
- Records: 7,043 customers
- Features: 21 columns
- Target variable: Churn (Yes/No)

The cleaned dataset is used for analysis, model training, and monitoring.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data analysis and application development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| SciPy | Statistical drift detection |
| Scikit-learn | Machine learning |
| Joblib | Saving and loading ML models |
| MySQL | SQL analysis |
| Power BI | Interactive dashboard |
| Streamlit | Prediction web application |
| FastAPI | REST API development |
| Docker | Application containerization |
| MLflow | Experiment tracking |
| Pytest | API testing |
| Render | Cloud deployment |
| VS Code | Development environment |
| Git & GitHub | Version control |

## Project Workflow

1. Data collection
2. Data cleaning using Python
3. Exploratory Data Analysis (EDA)
4. SQL analysis using MySQL
5. Power BI dashboard development
6. Machine learning model training
7. Model evaluation and comparison
8. Model saving and loading
9. Streamlit application development
10. FastAPI prediction API development
11. API testing using Pytest
12. Docker containerization
13. MLflow experiment tracking
14. Cloud deployment using Render
15. Statistical data drift monitoring
16. Visual monitoring report generation

## Key Findings

- Overall customer churn rate: 26.54%.
- Month-to-month contract churn rate: 42.71%.
- Two-year contract churn rate: 2.83%.
- Fiber optic internet churn rate: 41.89%.
- Electronic check payment churn rate: 45.29%.

## Machine Learning Models

Three classification models were trained and evaluated in the original model comparison.

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 74.02% | 50.69% | 78.88% | 61.72% | 82.84% |
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.16% |
| Random Forest | 77.00% | 55.90% | 63.37% | 59.40% | 82.25% |

**Original selected model: Decision Tree**

The Decision Tree was selected based on its highest F1-score of 61.72% in the original comparison.

The saved model is used by the Streamlit application and FastAPI prediction service.

Model location:

`07_Machine_Learning/saved_models/best_churn_model.pkl`

### Additional MLflow Model Comparison

A separate experiment was conducted using MLflow to train and compare fresh model pipelines.

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| Random Forest | 78.64% | 62.54% | 48.66% | 54.74% | 81.85% |
| Decision Tree | 72.11% | 47.55% | 49.20% | 48.36% | 64.77% |

Logistic Regression achieved the highest F1-score in this separate experiment.

**Note:** This comparison is separate from the original model evaluation. The deployed prediction service continues to use the original saved Decision Tree model.

## Streamlit Customer Churn Prediction Application

An interactive web application was developed using Streamlit.

### Application Features

- **Single Customer Prediction:** Enter customer information and predict churn.
- **Batch Prediction:** Upload a CSV file to predict churn for multiple customers.
- **Prediction Results:** View predicted churn outcomes.
- **Download Results:** Download batch prediction results as a CSV file.
- **Clear / Reset:** Clear the current session and start a new prediction round.

### Run Streamlit Application

```bash
streamlit run app.py
```

## FastAPI Prediction API

A REST API was developed using FastAPI to serve the trained machine learning model.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | Health check |
| POST | `/predict` | Predict customer churn |

### Live API Deployment

**Render URL:**

https://customer-churn-analysis-dgv9.onrender.com

**API Documentation (Swagger UI):**

https://customer-churn-analysis-dgv9.onrender.com/docs

**Health Check:**

https://customer-churn-analysis-dgv9.onrender.com/health

### Example Prediction Response

```json
{
  "prediction": "Yes",
  "churn_probability": 75.27,
  "risk_level": "High"
}
```

The API returns:
- Predicted churn outcome.
- Churn probability.
- Customer risk category.

## Docker Containerization

The FastAPI application is containerized using Docker.

Docker provides a consistent environment for running the API and its dependencies.

### Build Docker Image

```bash
docker build -t customer-churn-api .
```

### Run Docker Container

```bash
docker run -d --name churn-api -p 8000:8000 customer-churn-api
```

### Test Local API

Open:

`http://localhost:8000/docs`

## MLflow Experiment Tracking

MLflow is used to track machine learning experiments and compare model performance.

### Implemented Features

- Experiment creation.
- Model parameter logging.
- Evaluation metric logging.
- Model comparison across multiple runs.
- Experiment visualization through the MLflow UI.

### Start MLflow UI

```bash
python -m mlflow ui --host 127.0.0.1 --port 5000
```

Open:

`http://127.0.0.1:5000`

Two experiments are maintained:

- `Customer_Churn_Prediction`
- `Customer_Churn_Model_Comparison`

## API Testing

Pytest and FastAPI TestClient are used to test the prediction API.

Four test cases were implemented:

1. Home endpoint test.
2. Health endpoint test.
3. Customer prediction test.
4. Invalid input test.

### Run Tests

```bash
python -m pytest -v
```

**Latest verified result:** 4 tests passed.

## Data Drift Monitoring

A statistical data drift monitoring system was developed using Pandas and SciPy.

It compares reference customer data with a simulated production dataset.

### Monitoring Techniques

- Kolmogorov-Smirnov (KS) test for numerical features.
- Chi-square test for categorical features.
- P-value threshold of 0.05 to flag potential drift.

### Monitoring Results

| Metric | Result |
|---|---:|
| Reference records | 7,043 |
| Production records | 1,000 |
| Features monitored | 19 |
| Features with potential drift | 14 |
| Features without detected drift | 5 |

### Visual Monitoring Report

The project generates an HTML report containing:

- Drift summary chart.
- Tenure distribution comparison.
- Monthly charges distribution comparison.
- Total charges distribution comparison.
- Detailed feature-level drift report.

Generated report location:

`09_Monitoring/monitoring_report/index.html`

To generate the statistical drift report:

```bash
python .\09_Monitoring\monitoring.py
```

To generate the visual monitoring report:

```bash
python .\09_Monitoring\Monitoring\create_monitoring_report.py
```

Open the generated HTML report:

```powershell
Start-Process .\09_Monitoring\monitoring_report\index.html
```

**Important:** The production dataset used in this demonstration is simulated. Detected statistical drift does not automatically indicate that model accuracy or prediction performance has declined. Actual performance monitoring requires production predictions and subsequently available customer outcomes.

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
├── 08_MLflow/
│   ├── track_experiments.py
│   ├── compare_models.py
│   └── model_comparison.csv
│
├── 09_Monitoring/
│   ├── create_production_data.py
│   ├── production_data.csv
│   ├── monitoring.py
│   ├── drift_report.csv
│   ├── Monitoring/
│   │   └── create_monitoring_report.py
│   └── monitoring_report/
│       ├── index.html
│       ├── drift_summary.png
│       ├── tenure_comparison.png
│       ├── MonthlyCharges_comparison.png
│       └── TotalCharges_comparison.png
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── tests/
│   └── test_api.py
│
├── app.py
├── app_backup.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Babymonster-coder/Customer-Churn-Analysis.git
```

### 2. Open the Project Folder

```bash
cd Customer-Churn-Analysis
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
python -m pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

### 7. Run the FastAPI Application

```bash
uvicorn api.main:app --reload
```

Open the local API documentation:

`http://127.0.0.1:8000/docs`

### 8. Run API Tests

```bash
python -m pytest -v
```

### 9. Run Data Drift Monitoring

```bash
python .\09_Monitoring\create_production_data.py
python .\09_Monitoring\monitoring.py
python .\09_Monitoring\Monitoring\create_monitoring_report.py
```

## Visualizations

The project includes:

- Overall churn distribution.
- Churn by contract type.
- Churn by internet service.
- Churn by payment method.
- Churn by monthly charges.
- Churn by customer tenure.
- Confusion matrix.
- Feature importance.
- Data drift summary.
- Reference versus production feature distributions.

## Business Recommendations

- Offer retention plans to month-to-month customers.
- Improve customer experience during the first year.
- Investigate dissatisfaction among fiber optic users.
- Review payment-related customer concerns.
- Use churn-risk predictions to prioritize retention campaigns.

## Future Improvements

- Integrate actual production data into monitoring.
- Monitor prediction and model performance over time.
- Add automated alerts when significant drift is detected.
- Validate and compare updated models before production replacement.
- Implement automated model retraining.
- Improve deployment monitoring and reliability.

## Conclusion

This project demonstrates an end-to-end application of Data Analytics, Machine Learning, and MLOps.

It combines Python, SQL, Power BI, Scikit-learn, Streamlit, FastAPI, Docker, MLflow, and Render to analyze customer behavior, predict churn, deploy a machine learning API, track experiments, and monitor statistical data drift.

## Author

**Saumya Shukla**

- GitHub: [Babymonster-coder](https://github.com/Babymonster-coder)
- LinkedIn: [Saumya Shukla](https://linkedin.com/in/saumya-shukla-690a75346)
