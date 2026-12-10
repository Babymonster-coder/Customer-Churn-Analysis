
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "07_Machine_Learning"
    / "saved_models"
    / "best_churn_model.pkl"
)

FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# ============================================================
# 2. LOAD MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the machine learning model: {error}")
    st.stop()


# ============================================================
# 3. SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

if "batch_filename" not in st.session_state:
    st.session_state.batch_filename = None


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def risk_level(probability):
    if probability < 30:
        return "Low"
    elif probability < 60:
        return "Medium"
    return "High"


def prepare_features(data):
    data = data.copy()

    # Remove spaces from column names
    data.columns = data.columns.astype(str).str.strip()

    # Convert numeric features
    for column in NUMERIC_FEATURES:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    # Keep features in exact model order
    return data[FEATURES]


def predict_customers(data):
    prepared_data = prepare_features(data)

    predictions = model.predict(prepared_data)

    probabilities = model.predict_proba(prepared_data)

    classes = list(model.classes_)

    yes_index = classes.index("Yes")

    churn_probabilities = probabilities[:, yes_index] * 100

    output = pd.DataFrame({
        "Predicted Churn": predictions,
        "Churn Probability (%)": np.round(
            churn_probabilities, 2
        )
    })

    output["Risk Level"] = output[
        "Churn Probability (%)"
    ].apply(risk_level)

    return output


def add_history(source, customer_id, prediction, probability):
    st.session_state.prediction_history.append({
        "Date & Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Source": source,
        "Customer ID": customer_id,
        "Prediction": prediction,
        "Churn Probability (%)": round(
            float(probability), 2
        ),
        "Risk Level": risk_level(float(probability))
    })


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:
    st.title("📊 Churn Prediction")

    st.write(
        "Machine Learning based customer churn "
        "prediction application."
    )

    st.divider()

    st.subheader("Project Features")

    st.markdown("""
    - Single Customer Prediction
    - Bulk CSV Prediction
    - Churn Probability
    - Customer Risk Analysis
    - Dashboard Analytics
    - Prediction History
    - Download Results
    """)

    st.divider()

    st.caption("Developed using Python, Pandas, Scikit-learn and Streamlit")


# ============================================================
# 6. MAIN HEADER
# ============================================================

st.title("📊 Customer Churn Prediction System")

st.write(
    "Predict customer churn probability, identify high-risk "
    "customers and support customer retention decisions."
)

st.info(
    "This application uses your previously trained and saved "
    "machine learning model."
)


# ============================================================
# 7. SINGLE CUSTOMER PREDICTION
# ============================================================

st.header("👤 Single Customer Prediction")

st.write(
    "Enter customer information below to estimate "
    "their likelihood of leaving the company."
)

with st.form("single_customer_form"):

    st.subheader("Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

    with col3:
        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    st.subheader("Customer Services")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

    with col2:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    st.subheader("Billing Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with col2:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    with col3:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=100000.0,
        value=840.0,
        step=10.0
    )

    single_submit = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


if single_submit:

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    try:
        prediction_result = predict_customers(customer_data)

        prediction = prediction_result.iloc[0][
            "Predicted Churn"
        ]

        probability = prediction_result.iloc[0][
            "Churn Probability (%)"
        ]

        risk = risk_level(probability)

        add_history(
            "Single Customer",
            "Individual",
            prediction,
            probability
        )

        st.divider()
        st.subheader("Prediction Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            if prediction == "Yes":
                st.error("⚠️ Predicted: Likely to Churn")
            else:
                st.success("✅ Predicted: Likely to Stay")

        with col2:
            st.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )

        with col3:
            st.metric(
                "Risk Level",
                risk
            )

        st.progress(
            min(max(float(probability) / 100, 0.0), 1.0)
        )

        st.caption(
            "Probability is a model estimate, not a guarantee "
            "of the customer's actual future behavior."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# ============================================================
# 8. BULK CUSTOMER PREDICTION
# ============================================================

st.divider()
st.header("📁 Bulk Customer Prediction")

st.write(
    "Upload a CSV file containing customer information "
    "to predict churn for multiple customers."
)

uploaded_file = st.file_uploader(
    "Upload Customer CSV",
    type=["csv"],
    key="bulk_csv_upload"
)

if uploaded_file is not None:

    try:
        uploaded_df = pd.read_csv(uploaded_file)

        uploaded_df.columns = (
            uploaded_df.columns.astype(str).str.strip()
        )

        st.subheader("Uploaded Dataset Preview")

        st.dataframe(
            uploaded_df.head(10),
            use_container_width=True
        )

        missing_features = [
            feature for feature in FEATURES
            if feature not in uploaded_df.columns
        ]

        if missing_features:
            st.error(
                "The uploaded file is missing these required "
                f"features: {', '.join(missing_features)}"
            )

        else:

            if st.button(
                "🚀 Run Bulk Churn Prediction",
                use_container_width=True
            ):

                try:
                    feature_data = uploaded_df[FEATURES].copy()

                    results = predict_customers(feature_data)

                    customer_ids = (
                        uploaded_df["customerID"].astype(str)
                        if "customerID" in uploaded_df.columns
                        else pd.Series(
                            [
                                f"Customer_{i+1}"
                                for i in range(len(uploaded_df))
                            ]
                        )
                    )

                    results.insert(
                        0,
                        "Customer ID",
                        customer_ids.values
                    )

                    st.session_state.batch_results = results

                    st.session_state.batch_filename = (
                        uploaded_file.name
                    )

                    for _, row in results.iterrows():
                        add_history(
                            "Bulk CSV",
                            row["Customer ID"],
                            row["Predicted Churn"],
                            row["Churn Probability (%)"]
                        )

                    st.success(
                        f"Prediction completed for "
                        f"{len(results)} customers!"
                    )

                except Exception as error:
                    st.error(
                        f"Bulk prediction failed: {error}"
                    )

    except Exception as error:
        st.error(f"Unable to read CSV file: {error}")


# ============================================================
# 9. BULK RESULTS AND ANALYTICS
# ============================================================

if st.session_state.batch_results is not None:

    results_df = st.session_state.batch_results.copy()

    st.divider()
    st.header("📈 Customer Prediction Dashboard")

    total_customers = len(results_df)

    churn_customers = (
        results_df["Predicted Churn"] == "Yes"
    ).sum()

    stay_customers = (
        results_df["Predicted Churn"] == "No"
    ).sum()

    high_risk_customers = (
        results_df["Risk Level"] == "High"
    ).sum()

    medium_risk_customers = (
        results_df["Risk Level"] == "Medium"
    ).sum()

    low_risk_customers = (
        results_df["Risk Level"] == "Low"
    ).sum()

    churn_rate = (
        churn_customers / total_customers * 100
        if total_customers > 0 else 0
    )

    st.subheader("Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Predicted Churn",
        f"{churn_customers:,}"
    )

    col3.metric(
        "Predicted Stay",
        f"{stay_customers:,}"
    )

    col4.metric(
        "Predicted Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.subheader("Customer Churn Distribution")

    distribution_df = pd.DataFrame({
        "Prediction": ["Likely to Churn", "Likely to Stay"],
        "Customers": [churn_customers, stay_customers]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(
            distribution_df.set_index("Prediction")
        )

    with col2:
        st.dataframe(
            distribution_df,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Customer Risk Distribution")

    risk_df = pd.DataFrame({
        "Risk Level": ["High", "Medium", "Low"],
        "Customers": [
            high_risk_customers,
            medium_risk_customers,
            low_risk_customers
        ]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(
            risk_df.set_index("Risk Level")
        )

    with col2:
        st.dataframe(
            risk_df,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Churn Probability Analysis")

    probability_chart = results_df[
        ["Customer ID", "Churn Probability (%)"]
    ].head(30).copy()

    probability_chart = probability_chart.set_index(
        "Customer ID"
    )

    st.bar_chart(probability_chart)

    st.caption(
        "Showing the first 30 customers in the probability chart."
    )

    st.subheader("Customer Risk Insights")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "High Risk Customers",
        high_risk_customers
    )

    col2.metric(
        "Medium Risk Customers",
        medium_risk_customers
    )

    col3.metric(
        "Low Risk Customers",
        low_risk_customers
    )

    st.subheader("🚨 High Risk Customer Details")

    high_risk_df = results_df[
        results_df["Risk Level"] == "High"
    ].sort_values(
        "Churn Probability (%)",
        ascending=False
    )

    if len(high_risk_df) > 0:
        st.dataframe(
            high_risk_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success(
            "No customers fall into the High Risk category."
        )

    st.subheader("Complete Prediction Results")

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction Results CSV",
        data=csv_data,
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# 10. PREDICTION HISTORY
# ============================================================

st.divider()
st.header("🕒 Prediction History")

history_df = pd.DataFrame(
    st.session_state.prediction_history
)

if not history_df.empty:

    st.write(
        "Predictions made during this current application session."
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    history_csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction History",
        data=history_csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info(
        "No predictions have been recorded in this session yet."
    )


# ============================================================
# 11. ABOUT APPLICATION
# ============================================================

st.divider()
st.header("ℹ️ About This Application")

st.markdown("""
### Customer Churn Prediction System

This application uses a trained Machine Learning model to
estimate whether a telecom customer may leave the company.

**Technology Stack**
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

**Application Features**
- Individual customer prediction
- Bulk CSV customer prediction
- Churn probability estimation
- Customer risk categorization
- Dashboard analytics
- High-risk customer identification
- Downloadable prediction reports
- Session-based prediction history

**Purpose**

The application can help businesses identify customers who
may be at risk of leaving and support customer retention
planning.

**Important**

Predictions are estimates generated by a machine learning
model. They are not guarantees of customer behavior.
""")

st.caption(
    "Customer Churn Prediction Project | Streamlit Application"
)
