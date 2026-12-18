
from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


# Sample customer for testing
sample_customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}


# Test 1: Home endpoint
def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "success"


# Test 2: Health endpoint
def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


# Test 3: Customer prediction
def test_customer_prediction():

    response = client.post(
        "/predict",
        json=sample_customer
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["Yes", "No"]

    assert 0 <= result["churn_probability"] <= 100

    assert result["risk_level"] in [
        "Low",
        "Medium",
        "High"
    ]


# Test 4: Invalid customer input
def test_invalid_customer_input():

    invalid_customer = sample_customer.copy()

    invalid_customer["tenure"] = -1

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422
