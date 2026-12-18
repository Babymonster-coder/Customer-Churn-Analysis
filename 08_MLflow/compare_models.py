
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "01_Datasets" /
    "Telco-Customer-Churn-Cleaned.csv"
)


# 2. Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"]

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]


# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 5. Define models
models = {
    "Logistic_Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision_Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# 6. Create MLflow experiment
mlflow.set_experiment("Customer_Churn_Model_Comparison")

results = []


# 7. Train, evaluate and track models
for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)

    positive_index = list(pipeline.classes_).index("Yes")
    churn_probabilities = probabilities[:, positive_index]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, pos_label="Yes"
        ),
        "recall": recall_score(
            y_test, predictions, pos_label="Yes"
        ),
        "f1_score": f1_score(
            y_test, predictions, pos_label="Yes"
        ),
        "roc_auc": roc_auc_score(
            (y_test == "Yes").astype(int),
            churn_probabilities
        )
    }

    # Log experiment
    with mlflow.start_run(run_name=model_name):

        mlflow.log_param("model_type", model_name)
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("dataset_rows", len(df))

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="churn_model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
            ]
        )

    results.append({
        "Model": model_name,
        **metrics
    })

    print(f"{model_name} completed!")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


# 8. Save comparison results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

OUTPUT_PATH = BASE_DIR / "08_MLflow" / "model_comparison.csv"

results_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 50)
print("ALL MODEL EXPERIMENTS COMPLETED!")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nComparison saved at:", OUTPUT_PATH)
