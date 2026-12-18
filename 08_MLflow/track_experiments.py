
import mlflow
import mlflow.sklearn
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "07_Machine_Learning"
    / "saved_models"
    / "best_churn_model.pkl"
)

DATA_PATH = (
    BASE_DIR
    / "01_Datasets"
    / "Telco-Customer-Churn-Cleaned.csv"
)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"]

print("Dataset loaded:", df.shape)


# ==========================================
# 3. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

print("Generating predictions...")

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]


# ==========================================
# 6. CALCULATE PERFORMANCE METRICS
# ==========================================

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, pos_label="Yes"
    ),
    "recall": recall_score(
        y_test, y_pred, pos_label="Yes"
    ),
    "f1_score": f1_score(
        y_test, y_pred, pos_label="Yes"
    ),
    "roc_auc": roc_auc_score(
        (y_test == "Yes").astype(int),
        y_probability
    )
}

print("\nModel Performance:")

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# 7. CREATE MLFLOW EXPERIMENT
# ==========================================

mlflow.set_experiment("Customer_Churn_Prediction")


# ==========================================
# 8. TRACK EXPERIMENT
# ==========================================

with mlflow.start_run(run_name="Decision_Tree_Model"):

    # Log parameters
    mlflow.log_param("model_type", "Decision Tree")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("dataset_rows", len(df))
    mlflow.log_param("dataset_columns", len(df.columns))

    # Log metrics
    mlflow.log_metrics(metrics)

    # Log trained model
    mlflow.sklearn.log_model(
        sk_model=model,
        name="decision_tree_model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )

    # Display run information
    run_id = mlflow.active_run().info.run_id

    print("\n" + "=" * 45)
    print("MLFLOW EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("=" * 45)

    print("Experiment: Customer_Churn_Prediction")
    print("Model: Decision Tree")
    print("Run ID:", run_id)

    print("\nTracked Metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
