
# ============================================================
# CUSTOMER CHURN ANALYSIS & PREDICTION PROJECT
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

import pandas as pd

# ------------------------------------------------------------
# STEP 1: LOAD CLEANED DATASET
# ------------------------------------------------------------

df = pd.read_csv(
    "01_Datasets/Telco-Customer-Churn-Cleaned.csv"
)

print("\n========== DATASET OVERVIEW ==========")

print("Total Customers:", len(df))
print("Total Columns:", len(df.columns))
print("Dataset Shape:", df.shape)


# ------------------------------------------------------------
# STEP 2: OVERALL CUSTOMER CHURN ANALYSIS
# ------------------------------------------------------------

print("\n========== CUSTOMER CHURN COUNT ==========")

print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGE ==========")

churn_percentage = (
    df["Churn"].value_counts(normalize=True) * 100
)

print(churn_percentage.round(2))


# ------------------------------------------------------------
# STEP 3: CHURN ANALYSIS BY CONTRACT TYPE
# ------------------------------------------------------------

print("\n========== CHURN BY CONTRACT TYPE ==========")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"]
)

print(contract_churn)

print("\n========== CHURN RATE BY CONTRACT TYPE ==========")

contract_churn_rate = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_churn_rate.round(2))


# ------------------------------------------------------------
# STEP 4: CHURN ANALYSIS BY INTERNET SERVICE
# ------------------------------------------------------------

print("\n========== CHURN BY INTERNET SERVICE ==========")

internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"]
)

print(internet_churn)

print("\n========== CHURN RATE BY INTERNET SERVICE ==========")

internet_churn_rate = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(internet_churn_rate.round(2))


# ------------------------------------------------------------
# STEP 5: CHURN ANALYSIS BY PAYMENT METHOD
# ------------------------------------------------------------

print("\n========== CHURN BY PAYMENT METHOD ==========")

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"]
)

print(payment_churn)

print("\n========== CHURN RATE BY PAYMENT METHOD ==========")

payment_churn_rate = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print(payment_churn_rate.round(2))


# ------------------------------------------------------------
# STEP 6: MONTHLY CHARGES ANALYSIS
# ------------------------------------------------------------

print("\n========== MONTHLY CHARGES ANALYSIS ==========")

monthly_charges = df.groupby("Churn")[
    "MonthlyCharges"
].mean()

print(monthly_charges.round(2))


# ------------------------------------------------------------
# STEP 7: TOTAL CHARGES ANALYSIS
# ------------------------------------------------------------

print("\n========== TOTAL CHARGES ANALYSIS ==========")

total_charges = df.groupby("Churn")[
    "TotalCharges"
].mean()

print(total_charges.round(2))


# ------------------------------------------------------------
# STEP 8: CUSTOMER TENURE ANALYSIS
# ------------------------------------------------------------

print("\n========== TENURE ANALYSIS ==========")

tenure_analysis = df.groupby("Churn")[
    "tenure"
].mean()

print(tenure_analysis.round(2))


# ------------------------------------------------------------
# STEP 9: CHURN ANALYSIS BY GENDER
# ------------------------------------------------------------

print("\n========== CHURN BY GENDER ==========")

gender_churn = pd.crosstab(
    df["gender"],
    df["Churn"],
    normalize="index"
) * 100

print(gender_churn.round(2))


# ------------------------------------------------------------
# STEP 10: CHURN ANALYSIS BY SENIOR CITIZEN
# ------------------------------------------------------------

print("\n========== CHURN BY SENIOR CITIZEN ==========")

senior_churn = pd.crosstab(
    df["SeniorCitizen"],
    df["Churn"],
    normalize="index"
) * 100

print(senior_churn.round(2))


# ------------------------------------------------------------
# STEP 11: CHURN ANALYSIS BY PARTNER STATUS
# ------------------------------------------------------------

print("\n========== CHURN BY PARTNER STATUS ==========")

partner_churn = pd.crosstab(
    df["Partner"],
    df["Churn"],
    normalize="index"
) * 100

print(partner_churn.round(2))


# ------------------------------------------------------------
# STEP 12: CHURN ANALYSIS BY DEPENDENTS
# ------------------------------------------------------------

print("\n========== CHURN BY DEPENDENTS ==========")

dependents_churn = pd.crosstab(
    df["Dependents"],
    df["Churn"],
    normalize="index"
) * 100

print(dependents_churn.round(2))


# ------------------------------------------------------------
# STEP 13: CHURN ANALYSIS BY PAPERLESS BILLING
# ------------------------------------------------------------

print("\n========== CHURN BY PAPERLESS BILLING ==========")

paperless_churn = pd.crosstab(
    df["PaperlessBilling"],
    df["Churn"],
    normalize="index"
) * 100

print(paperless_churn.round(2))


# ------------------------------------------------------------
# STEP 14: FINAL EDA MESSAGE
# ------------------------------------------------------------

print("\n================================================")
print("CUSTOMER CHURN EXPLORATORY DATA ANALYSIS COMPLETED")
print("================================================")
