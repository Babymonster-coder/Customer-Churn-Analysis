
# ==========================================
# CUSTOMER CHURN - MODEL EVALUATION
# ==========================================

import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "01_Datasets" / "Telco-Customer-Churn-Cleaned.csv"

MODEL_PATH = BASE_DIR / "07_Machine_Learning" / "saved_models" / "best_churn_model.pkl"

OUTPUT_DIR = BASE_DIR / "05_Visualization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = df["Churn"].astype(str).str.strip()
df = df[df["Churn"].isin(["Yes", "No"])].copy()

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"]

# Same train-test split as model training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load saved best model
model = joblib.load(MODEL_PATH)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, list(model.classes_).index("Yes")]

# Evaluation
print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions, pos_label="Yes"))
print("Recall:", recall_score(y_test, predictions, pos_label="Yes"))
print("F1 Score:", f1_score(y_test, predictions, pos_label="Yes"))
print("ROC AUC:", roc_auc_score((y_test == "Yes").astype(int), probabilities))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Confusion Matrix
cm = confusion_matrix(y_test, predictions, labels=["No", "Yes"])

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot(cmap="Purples", values_format="d")
plt.title("Customer Churn - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")