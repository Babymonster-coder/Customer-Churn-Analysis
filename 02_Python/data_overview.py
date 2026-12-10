# Import Pandas library
import pandas as pd

# Load the customer churn dataset
file_path = "01_Datasets/Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

# Display basic dataset information
print("\n========== CUSTOMER CHURN DATASET ==========")

print("\nFirst 5 Customers:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())
print("\n========== TOTAL CHARGES INVESTIGATION ==========")

print("\nTotalCharges Data Type:")
print(df["TotalCharges"].dtype)

print("\nFirst 20 TotalCharges Values:")
print(df["TotalCharges"].head(20).tolist())

print("\nEmpty or Blank TotalCharges:")
print((df["TotalCharges"].str.strip() == "").sum())

print("\nUnique Churn Values:")
print(df["Churn"].value_counts())
print("\n========== BLANK RECORD INVESTIGATION ==========")

blank_records = df[
    df["TotalCharges"].str.strip() == ""
]

print(blank_records[
    ["customerID", "tenure", "MonthlyCharges",
     "TotalCharges", "Churn"]
])

print("\nTotal blank records:", len(blank_records))