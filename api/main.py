
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# =========================================================
# PATHS AND MODEL
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "07_Machine_Learning"
    / "saved_models"
    / "best_churn_model.pkl"
)

FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API for predicting customer churn using a trained ML model.",
    version="1.0.0"
)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# =========================================================
# CUSTOMER INPUT SCHEMA
# =========================================================

class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def risk_level(probability):

    if probability < 30:
        return "Low"

    elif probability < 60:
        return "Medium"

    return "High"


# =========================================================
# HOME ENDPOINT
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running",
        "status": "success",
        "docs": "/docs"
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# =========================================================
# SINGLE CUSTOMER PREDICTION
# =========================================================

@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:

        input_data = pd.DataFrame(
            [customer.model_dump()]
        )

        input_data = input_data[FEATURES].copy()

        for column in NUMERIC_COLUMNS:
            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="coerce"
            )

        if input_data.isnull().any().any():
            raise ValueError("Invalid or missing numeric values.")

        prediction = model.predict(input_data)[0]

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)

            classes = list(model.classes_)

            if "Yes" in classes:
                yes_index = classes.index("Yes")
                churn_probability = float(
                    probabilities[0][yes_index] * 100
                )
            else:
                churn_probability = 0.0

        else:

            churn_probability = (
                100.0 if prediction == "Yes" else 0.0
            )

        return {
            "prediction": str(prediction),
            "churn_probability": round(
                churn_probability, 2
            ),
            "risk_level": risk_level(
                churn_probability
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
