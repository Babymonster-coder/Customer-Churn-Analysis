
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

REFERENCE_PATH = (
    BASE_DIR / "01_Datasets" /
    "Telco-Customer-Churn-Cleaned.csv"
)

PRODUCTION_PATH = (
    BASE_DIR / "09_Monitoring" /
    "production_data.csv"
)

REPORT_PATH = (
    BASE_DIR / "09_Monitoring" /
    "drift_report.csv"
)

# Load datasets
reference = pd.read_csv(REFERENCE_PATH)
production = pd.read_csv(PRODUCTION_PATH)

# Remove target and customer ID if present
reference = reference.drop(
    columns=["customerID", "Churn"],
    errors="ignore"
)

production = production.drop(
    columns=["customerID", "Churn"],
    errors="ignore"
)

# Numerical and categorical features
numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    col for col in reference.columns
    if col not in numerical_features
]

results = []

print("\nCUSTOMER CHURN - DATA DRIFT MONITORING")
print("=" * 55)

# Numerical feature drift using KS test
for feature in numerical_features:

    ref_values = reference[feature].dropna()
    prod_values = production[feature].dropna()

    statistic, p_value = ks_2samp(
        ref_values,
        prod_values
    )

    results.append({
        "feature": feature,
        "feature_type": "Numerical",
        "reference_mean": ref_values.mean(),
        "production_mean": prod_values.mean(),
        "test_statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < 0.05
    })

# Categorical feature drift using Chi-square test
for feature in categorical_features:

    ref_values = reference[feature].fillna("Missing").astype(str)
    prod_values = production[feature].fillna("Missing").astype(str)

    combined = pd.concat([
        pd.DataFrame({
            "dataset": "Reference",
            "value": ref_values
        }),
        pd.DataFrame({
            "dataset": "Production",
            "value": prod_values
        })
    ])

    contingency_table = pd.crosstab(
        combined["dataset"],
        combined["value"]
    )

    if contingency_table.shape[1] < 2:
        statistic, p_value = 0.0, 1.0
    else:
        statistic, p_value, _, _ = chi2_contingency(
            contingency_table
        )

    results.append({
        "feature": feature,
        "feature_type": "Categorical",
        "reference_mean": None,
        "production_mean": None,
        "test_statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < 0.05
    })

# Create report
report = pd.DataFrame(results)

report = report.sort_values(
    by="p_value"
)

report.to_csv(
    REPORT_PATH,
    index=False
)

# Summary
drift_count = report["drift_detected"].sum()
total_features = len(report)

print("\nDRIFT REPORT")
print(report.to_string(index=False))

print("\n" + "=" * 55)
print("MONITORING SUMMARY")
print("=" * 55)

print("Reference records:", len(reference))
print("Production records:", len(production))
print("Total features monitored:", total_features)
print("Features with potential drift:", drift_count)

if drift_count > 0:
    print("\nWARNING: Potential data drift detected!")
else:
    print("\nNo potential data drift detected.")

print("\nReport saved at:", REPORT_PATH)
