import pandas as pd
import matplotlib.pyplot as plt
import os

# Load cleaned dataset
df = pd.read_csv("01_Datasets/Telco-Customer-Churn-Cleaned.csv")

# Create visualization folder
os.makedirs("05_Visualization", exist_ok=True)

# 1. Overall Customer Churn
df["Churn"].value_counts().reindex(["No", "Yes"]).plot(
    kind="bar", title="Overall Customer Churn"
)
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("05_Visualization/01_overall_churn.png")
plt.close()

# 2. Churn by Contract
contract = pd.crosstab(
    df["Contract"], df["Churn"], normalize="index"
) * 100

contract["Yes"].plot(kind="bar", title="Churn Rate by Contract")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("05_Visualization/02_contract_churn.png")
plt.close()

# 3. Churn by Internet Service
internet = pd.crosstab(
    df["InternetService"], df["Churn"], normalize="index"
) * 100

internet["Yes"].plot(kind="bar", title="Churn by Internet Service")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("05_Visualization/03_internet_churn.png")
plt.close()

# 4. Churn by Payment Method
payment = pd.crosstab(
    df["PaymentMethod"], df["Churn"], normalize="index"
) * 100

payment["Yes"].plot(kind="bar", title="Churn by Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("05_Visualization/04_payment_churn.png")
plt.close()

# 5. Average Monthly Charges
df.groupby("Churn")["MonthlyCharges"].mean().plot(
    kind="bar", title="Average Monthly Charges by Churn"
)
plt.ylabel("Average Monthly Charges")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("05_Visualization/05_monthly_charges.png")
plt.close()

# 6. Average Customer Tenure
df.groupby("Churn")["tenure"].mean().plot(
    kind="bar", title="Average Customer Tenure by Churn"
)
plt.ylabel("Average Tenure (Months)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("05_Visualization/06_customer_tenure.png")
plt.close()

print("\nALL 6 VISUALIZATIONS CREATED SUCCESSFULLY!")
print("Check your 05_Visualization folder.")
