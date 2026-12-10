
# ==========================================
# CUSTOMER CHURN ANALYSIS - DATA CLEANING
# ==========================================

import pandas as pd

# Step 1: Load the original dataset
df = pd.read_csv("01_Datasets/Telco-Customer-Churn.csv")

print("Original Dataset Shape:", df.shape)

# Step 2: Remove unnecessary spaces
df["TotalCharges"] = df["TotalCharges"].str.strip()

# Step 3: Convert TotalCharges into numbers
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Step 4: Replace missing values with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Step 5: Check data types
print("\nUpdated Data Types:")
print(df.dtypes)

# Step 6: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 7: Check duplicates
print("\nDuplicate Records:", df.duplicated().sum())

# Step 8: Save cleaned dataset
df.to_csv(
    "01_Datasets/Telco-Customer-Churn-Cleaned.csv",
    index=False
)

print("\nCleaned Dataset Shape:", df.shape)
print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")
