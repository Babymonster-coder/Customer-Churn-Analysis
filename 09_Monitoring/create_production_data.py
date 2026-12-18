
import pandas as pd

# Load original cleaned dataset
reference = pd.read_csv(
    "01_Datasets/Telco-Customer-Churn-Cleaned.csv"
)

# Remove columns not used as model input
reference = reference.drop(
    columns=["customerID", "Churn"],
    errors="ignore"
)

# Select 1,000 customers with shorter tenure
production = reference[
    reference["tenure"] <= 24
].sample(
    n=1000,
    random_state=42
).copy()

# Simulate changes in incoming customer data
production["MonthlyCharges"] = (
    production["MonthlyCharges"] + 10
).clip(18.25, 118.75)

# Save simulated production data
production.to_csv(
    "09_Monitoring/production_data.csv",
    index=False
)

print("Production data generated successfully!")
print("Number of records:", len(production))
print("Number of features:", len(production.columns))
print("\nProduction data preview:")
print(production.head())

print("\nProduction dataset saved successfully!")
