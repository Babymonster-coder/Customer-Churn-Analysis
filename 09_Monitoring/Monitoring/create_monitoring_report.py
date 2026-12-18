
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

# File is inside 09_Monitoring/Monitoring
# Move BASE_DIR one level up to 09_Monitoring
BASE_DIR = Path(__file__).resolve().parent.parent

PROJECT_DIR = BASE_DIR.parent

reference_path = (
    PROJECT_DIR / "01_Datasets" / "Telco-Customer-Churn-Cleaned.csv"
)

production_path = BASE_DIR / "production_data.csv"
drift_path = BASE_DIR / "drift_report.csv"

# Output folder
output_dir = BASE_DIR / "monitoring_report"
output_dir.mkdir(exist_ok=True)

print("\nCUSTOMER CHURN - VISUAL MONITORING REPORT")
print("=" * 50)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

reference = pd.read_csv(reference_path)
production = pd.read_csv(production_path)
drift = pd.read_csv(drift_path)

# Remove customer ID and target columns
reference = reference.drop(
    columns=["customerID", "Churn"], errors="ignore"
)

production = production.drop(
    columns=["customerID", "Churn"], errors="ignore"
)

print("Datasets loaded successfully!")

# ==========================================
# 3. DRIFT SUMMARY CHART
# ==========================================

drift_counts = (
    drift["drift_detected"]
    .value_counts()
    .reindex([True, False], fill_value=0)
)

plt.figure(figsize=(8, 5))

plt.bar(
    ["Drift Detected", "No Drift"],
    drift_counts.values
)

plt.title("Customer Churn - Data Drift Summary")
plt.ylabel("Number of Features")
plt.tight_layout()

plt.savefig(output_dir / "drift_summary.png")
plt.close()

# ==========================================
# 4. NUMERICAL FEATURE COMPARISON CHARTS
# ==========================================

numeric_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

for feature in numeric_features:

    plt.figure(figsize=(9, 5))

    plt.hist(
        reference[feature].dropna(),
        bins=30,
        alpha=0.6,
        density=True,
        label="Reference Data"
    )

    plt.hist(
        production[feature].dropna(),
        bins=30,
        alpha=0.6,
        density=True,
        label="Production Data"
    )

    plt.title(f"{feature} Distribution Comparison")
    plt.xlabel(feature)
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_dir / f"{feature}_comparison.png")
    plt.close()

print("All comparison charts created!")

# ==========================================
# 5. PREPARE DRIFT REPORT TABLE
# ==========================================

drift_display = drift.copy()

drift_display["drift_detected"] = (
    drift_display["drift_detected"]
    .map({True: "Yes", False: "No"})
)

table_html = drift_display.to_html(
    index=False,
    border=0,
    classes="drift-table"
)

# ==========================================
# 6. GENERATE HTML REPORT
# ==========================================

drifted_features = int(
    drift["drift_detected"].sum()
)

total_features = len(drift)

html = f"""
<!DOCTYPE html>
<html>
<head>

    <title>Customer Churn Data Drift Report</title>

    <style>

        body {{
            font-family: Arial, sans-serif;
            margin: 35px;
            background: #f4f6f9;
            color: #222;
        }}

        h1, h2 {{
            color: #243b55;
        }}

        .card {{
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 10px;
        }}

        img {{
            max-width: 100%;
            height: auto;
        }}

        table {{
            border-collapse: collapse;
            width: 100%;
            background: white;
            font-size: 13px;
        }}

        th, td {{
            border: 1px solid #ddd;
            padding: 9px;
            text-align: left;
        }}

        th {{
            background: #243b55;
            color: white;
        }}

    </style>

</head>

<body>

    <h1>Customer Churn - Data Drift Monitoring</h1>

    <p>
        Comparison of reference data and simulated production data.
    </p>

    <div class="card">

        <h2>Drift Summary</h2>

        <p>Reference records: {len(reference)}</p>

        <p>Production records: {len(production)}</p>

        <p>Total features monitored: {total_features}</p>

        <p>Features with drift: {drifted_features}</p>

        <img src="drift_summary.png">

    </div>

    <div class="card">

        <h2>Numerical Feature Comparisons</h2>

        <h3>Tenure</h3>
        <img src="tenure_comparison.png">

        <h3>Monthly Charges</h3>
        <img src="MonthlyCharges_comparison.png">

        <h3>Total Charges</h3>
        <img src="TotalCharges_comparison.png">

    </div>

    <div class="card">

        <h2>Detailed Drift Report</h2>

        {table_html}

    </div>

    <div class="card">

        <h2>Important Note</h2>

        <p>
            This demonstration uses simulated production data.
            Statistical data drift does not automatically mean
            that model performance has declined.
        </p>

    </div>

</body>
</html>
"""

report_path = output_dir / "index.html"

report_path.write_text(
    html,
    encoding="utf-8"
)

# ==========================================
# 7. FINAL OUTPUT
# ==========================================

print("\nMONITORING REPORT GENERATED SUCCESSFULLY!")
print("=" * 50)

print("Total features:", total_features)
print("Features with drift:", drifted_features)

print("\nOutput folder:", output_dir)
print("HTML report:", report_path)

print("\nGenerated files:")
print("- drift_summary.png")
print("- tenure_comparison.png")
print("- MonthlyCharges_comparison.png")
print("- TotalCharges_comparison.png")
print("- index.html")
