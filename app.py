
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Customer Churn AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PATHS AND MODEL
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "07_Machine_Learning"
    / "saved_models"
    / "best_churn_model.pkl"
)

DATASET_PATH = (
    BASE_DIR
    / "01_Datasets"
    / "Telco-Customer-Churn-Cleaned.csv"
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

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426 0%, #0b1930 55%, #102447 100%);
    color: #eaf3ff;
}

[data-testid="stSidebar"] {
    background: #081326;
    border-right: 1px solid #183b68;
}

[data-testid="stSidebar"] * {
    color: #eaf3ff;
}

h1, h2, h3 {
    color: #f3f8ff !important;
}

p, label, span {
    color: #dce9fa;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #12294b, #0c1c35);
    border: 1px solid #244b7c;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}

div[data-testid="stMetric"] label {
    color: #a9c7ed !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #35d9ff !important;
}

div[data-testid="stForm"] {
    background: #0d1e38;
    border: 1px solid #244b7c;
    border-radius: 15px;
    padding: 20px;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #087cf0, #00b8e6);
    color: white;
    border: 0;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border: 1px solid #55e6ff;
    color: white;
    background: #0969c8;
}

div[data-testid="stFileUploader"] {
    background: #0d1e38;
    border: 1px dashed #2876bb;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #244b7c;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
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
    st.error(f"Unable to load model: {error}")
    st.info(
        "Check that best_churn_model.pkl exists inside "
        "07_Machine_Learning/saved_models."
    )
    st.stop()

# =========================================================
# SESSION STATE
# =========================================================
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

if "single_result" not in st.session_state:
    st.session_state.single_result = None

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def prepare_features(data):
    """Keep exactly the model's expected input feature columns."""
    data = data.copy()

    for column in FEATURES:
        if column not in data.columns:
            raise ValueError(
                f"Required feature missing: {column}"
            )

    data = data[FEATURES].copy()

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    return data


def get_churn_probability(input_data):
    """Return model predictions and probability of Churn=Yes."""
    predictions = model.predict(input_data)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)
        classes = list(model.classes_)

        if "Yes" in classes:
            yes_index = classes.index("Yes")
            churn_probabilities = probabilities[:, yes_index]
        else:
            churn_probabilities = np.zeros(len(input_data))
    else:
        churn_probabilities = np.where(
            predictions == "Yes", 1.0, 0.0
        )

    return predictions, churn_probabilities


def risk_level(probability):
    if probability < 30:
        return "Low"
    elif probability < 60:
        return "Medium"
    return "High"


def save_history(source, total, churn_count, churn_rate):
    st.session_state.prediction_history.append({
        "Date & Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Source": source,
        "Customers": int(total),
        "Predicted Churn": int(churn_count),
        "Predicted Churn Rate (%)": round(
            float(churn_rate), 2
        )
    })


def page_header(title, subtitle):
    st.markdown(f"# {title}")
    st.markdown(
        f"<p style='color:#9fc7ef;font-size:17px'>{subtitle}</p>",
        unsafe_allow_html=True
    )
    st.markdown("---")


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:15px 5px;">
            <div style="font-size:48px;">📡</div>
            <h2 style="color:#28d9ff;">CHURN AI</h2>
            <p style="color:#9fc7ef;">Predict • Analyze • Retain</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    selected_page = st.radio(
        "NAVIGATION",
        [
            "🏠 Home Dashboard",
            "🎯 Single Prediction",
            "📁 Batch Prediction",
            "📊 Analytics",
            "🕘 Prediction History",
            "ℹ️ About Project"
        ]
    )

    st.markdown("---")
    st.caption("Machine Learning • Streamlit")
    st.caption("Customer Retention Intelligence")


# =========================================================
# HOME DASHBOARD
# =========================================================
if selected_page == "🏠 Home Dashboard":

    page_header(
        "Customer Churn Prediction System",
        "An intelligent machine learning application "
        "to estimate customer churn risk."
    )

    st.success("ML Model Loaded Successfully")

    batch = st.session_state.batch_results

    if batch is not None and not batch.empty:
        total = len(batch)
        churn_count = (batch["Predicted Churn"] == "Yes").sum()
        stay_count = total - churn_count
        churn_rate = churn_count / total * 100
        avg_probability = batch["Churn Probability (%)"].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Customers Analyzed", f"{total:,}")
        c2.metric("Likely to Stay", f"{stay_count:,}")
        c3.metric("Likely to Churn", f"{churn_count:,}")
        c4.metric("Predicted Churn Rate", f"{churn_rate:.1f}%")

        st.markdown("### 📈 Latest Batch Overview")

        chart_data = pd.DataFrame({
            "Prediction": ["Likely to Stay", "Likely to Churn"],
            "Customers": [stay_count, churn_count]
        }).set_index("Prediction")

        st.bar_chart(chart_data)

        st.metric(
            "Average Churn Probability",
            f"{avg_probability:.2f}%"
        )

        st.info(
            "These dashboard metrics are based on your most "
            "recent batch prediction."
        )

    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Model", "Decision Tree")
        c2.metric("Input Features", "19")
        c3.metric("Prediction Modes", "Single + Batch")

        st.markdown("### 🚀 Get Started")

        st.markdown("""
        - **Single Prediction:** Enter one customer's details.
        - **Batch Prediction:** Upload a CSV containing multiple customers.
        - **Analytics:** Explore predictions and risk categories.
        - **History:** Review prediction runs during this session.
        """)

        st.info(
            "Upload a customer CSV in Batch Prediction to populate "
            "the dashboard with actual model-generated metrics."
        )

    st.markdown("---")
    st.markdown("### 🧠 How the application works")

    step1, step2, step3 = st.columns(3)

    step1.markdown("#### 1. Input")
    step1.write("Enter customer information or upload a CSV.")

    step2.markdown("#### 2. Predict")
    step2.write("The saved machine learning pipeline estimates churn.")

    step3.markdown("#### 3. Analyze")
    step3.write("Review probabilities, risk levels, and reports.")


# =========================================================
# SINGLE CUSTOMER PREDICTION
# =========================================================
elif selected_page == "🎯 Single Prediction":

    page_header(
        "Single Customer Prediction",
        "Enter customer attributes to estimate churn probability."
    )

    with st.form("single_prediction_form"):

        st.markdown("### 👤 Personal Information")

        col1, col2, col3 = st.columns(3)

        gender = col1.selectbox(
            "Gender", ["Female", "Male"]
        )

        senior = col2.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = col3.selectbox(
            "Partner", ["Yes", "No"]
        )

        col1, col2, col3 = st.columns(3)

        dependents = col1.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = col2.slider(
            "Tenure (Months)", 0, 72, 12
        )

        phone = col3.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        st.markdown("### 📡 Services")

        col1, col2, col3 = st.columns(3)

        multiple_lines = col1.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet = col2.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = col3.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        col1, col2, col3 = st.columns(3)

        online_backup = col1.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = col2.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = col3.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        col1, col2 = st.columns(2)

        streaming_tv = col1.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = col2.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        st.markdown("### 💳 Billing Information")

        col1, col2, col3 = st.columns(3)

        contract = col1.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = col2.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment = col3.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        col1, col2 = st.columns(2)

        monthly_charges = col1.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=2000.0,
            value=70.0,
            step=1.0
        )

        total_charges = col2.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=100000.0,
            value=840.0,
            step=10.0
        )

        submitted = st.form_submit_button(
            "⚡ Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        try:
            customer = prepare_features(customer)
            predictions, probabilities = get_churn_probability(customer)

            prediction = str(predictions[0])
            probability = float(probabilities[0]) * 100
            risk = risk_level(probability)

            st.session_state.single_result = {
                "prediction": prediction,
                "probability": probability,
                "risk": risk
            }

            save_history(
                "Single Customer",
                1,
                1 if prediction == "Yes" else 0,
                100 if prediction == "Yes" else 0
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    result = st.session_state.single_result

    if result is not None:
        st.markdown("---")
        st.markdown("## Prediction Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Prediction",
            "Likely to Churn" if result["prediction"] == "Yes"
            else "Likely to Stay"
        )

        col2.metric(
            "Churn Probability",
            f"{result['probability']:.2f}%"
        )

        col3.metric("Risk Level", result["risk"])

        st.progress(
            min(max(result["probability"] / 100, 0.0), 1.0)
        )

        if result["prediction"] == "Yes":
            st.warning(
                "The model predicts this customer may churn. "
                "Consider reviewing retention options."
            )
        else:
            st.success(
                "The model predicts this customer is more likely to stay."
            )

        st.caption(
            "This is a model estimate, not a guarantee of customer behavior."
        )
        if st.button("🔄 Clear & Start New Prediction"):
            st.session_state.single_result = None
            st.rerun()


# =========================================================
# BATCH PREDICTION
# =========================================================
elif selected_page == "📁 Batch Prediction":

    page_header(
        "Batch Customer Prediction",
        "Upload a CSV file to predict churn for multiple customers."
    )

    st.markdown("""
    **Required columns:** The 19 customer features used during model training.

    An optional `customerID` column will be retained in the report.
    """)

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        key="batch_csv_upload"
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)
            uploaded_df.columns = uploaded_df.columns.str.strip()

            st.markdown("### Uploaded Data Preview")
            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True
            )

            missing_features = [
                col for col in FEATURES
                if col not in uploaded_df.columns
            ]

            if missing_features:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_features)
                )

            else:
                if st.button(
                    "⚡ Predict Churn for All Customers",
                    use_container_width=True
                ):

                    try:
                        input_features = prepare_features(
                            uploaded_df
                        )

                        predictions, probabilities = (
                            get_churn_probability(input_features)
                        )

                        churn_percentages = probabilities * 100

                        result_df = pd.DataFrame()

                        if "customerID" in uploaded_df.columns:
                            result_df["CustomerID"] = (
                                uploaded_df["customerID"].values
                            )
                        else:
                            result_df["CustomerID"] = [
                                f"Customer_{i+1}"
                                for i in range(len(uploaded_df))
                            ]

                        result_df["Predicted Churn"] = predictions
                        result_df["Churn Probability (%)"] = (
                            np.round(churn_percentages, 2)
                        )
                        result_df["Risk Level"] = [
                            risk_level(p)
                            for p in churn_percentages
                        ]

                        st.session_state.batch_results = result_df

                        churn_count = int(
                            (result_df["Predicted Churn"] == "Yes").sum()
                        )

                        churn_rate = (
                            churn_count / len(result_df) * 100
                            if len(result_df) else 0
                        )

                        save_history(
                            "Batch CSV",
                            len(result_df),
                            churn_count,
                            churn_rate
                        )

                        st.success(
                            f"Successfully predicted {len(result_df):,} customers!"
                        )

                    except Exception as error:
                        st.error(f"Batch prediction error: {error}")

        except Exception as error:
            st.error(f"Could not read CSV: {error}")

    batch_results = st.session_state.batch_results

    if batch_results is not None:

        st.markdown("---")
        st.markdown("## Batch Results")

        total = len(batch_results)
        churn_count = int(
            (batch_results["Predicted Churn"] == "Yes").sum()
        )
        stay_count = total - churn_count
        churn_rate = churn_count / total * 100 if total else 0

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", f"{total:,}")
        c2.metric("Likely to Churn", f"{churn_count:,}")
        c3.metric("Likely to Stay", f"{stay_count:,}")
        c4.metric("Predicted Churn Rate", f"{churn_rate:.2f}%")

        st.dataframe(
            batch_results,
            use_container_width=True,
            height=400
        )

        st.markdown("### Prediction Distribution")

        distribution = batch_results[
            "Predicted Churn"
        ].value_counts()

        st.bar_chart(distribution)

        csv_data = batch_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv_data,
            file_name="customer_churn_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )
        if st.button("🔄 Clear Results & Start New Batch"):
            st.session_state.batch_results = None
            st.rerun()


# =========================================================
# ANALYTICS
# =========================================================
elif selected_page == "📊 Analytics":

    page_header(
        "Customer Churn Analytics",
        "Explore churn predictions, probability and risk segments."
    )

    batch = st.session_state.batch_results

    if batch is None or batch.empty:
        st.info(
            "First run a batch prediction to populate analytics."
        )

    else:
        total = len(batch)
        churn_count = int(
            (batch["Predicted Churn"] == "Yes").sum()
        )
        stay_count = total - churn_count

        high_risk = int(
            (batch["Risk Level"] == "High").sum()
        )
        medium_risk = int(
            (batch["Risk Level"] == "Medium").sum()
        )
        low_risk = int(
            (batch["Risk Level"] == "Low").sum()
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Churn Predictions", churn_count)
        c2.metric("Stay Predictions", stay_count)
        c3.metric("High Risk Customers", high_risk)

        st.markdown("### Churn vs Stay")

        churn_stay_chart = pd.DataFrame({
            "Prediction": ["Churn", "Stay"],
            "Customers": [churn_count, stay_count]
        }).set_index("Prediction")

        st.bar_chart(churn_stay_chart)

        st.markdown("### Risk Distribution")

        risk_chart = pd.DataFrame({
            "Risk Level": ["High", "Medium", "Low"],
            "Customers": [
                high_risk,
                medium_risk,
                low_risk
            ]
        }).set_index("Risk Level")

        st.bar_chart(risk_chart)

        st.markdown("### Churn Probability Distribution")

        st.bar_chart(
            batch["Churn Probability (%)"].value_counts(
                bins=10, sort=False
            )
        )

        st.markdown("### High Risk Customer Details")

        high_risk_df = batch[
            batch["Risk Level"] == "High"
        ].sort_values(
            "Churn Probability (%)",
            ascending=False
        )

        if high_risk_df.empty:
            st.success("No high-risk customers in this batch.")
        else:
            st.dataframe(
                high_risk_df,
                use_container_width=True
            )

        st.markdown("### Key Insights")

        st.write(
            f"• {churn_count:,} customers are predicted to churn."
        )

        st.write(
            f"• {high_risk:,} customers fall into the high-risk category."
        )

        st.write(
            f"• {medium_risk:,} customers fall into the medium-risk category."
        )

        st.write(
            f"• {low_risk:,} customers fall into the low-risk category."
        )


# =========================================================
# PREDICTION HISTORY
# =========================================================
elif selected_page == "🕘 Prediction History":

    page_header(
        "Prediction History",
        "Review prediction runs made during this active session."
    )

    history = st.session_state.prediction_history

    if not history:
        st.info(
            "No predictions recorded yet. Make a prediction first."
        )

    else:
        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        history_csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download History",
            data=history_csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Session History"):
            st.session_state.prediction_history = []
            st.rerun()

        st.caption(
            "History is stored in Streamlit session memory only. "
            "It is cleared when the session is reset."
        )


# =========================================================
# ABOUT PROJECT
# =========================================================
elif selected_page == "ℹ️ About Project":

    page_header(
        "About Customer Churn AI",
        "Machine Learning based Customer Churn Prediction Application."
    )

    st.markdown("""
    ## 🎓 Project Overview

    This project uses a trained machine learning pipeline to estimate
    whether a telecom customer may discontinue a service.

    ### Technologies

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Joblib
    - Streamlit
    - Matplotlib-compatible Streamlit charts

    ### Machine Learning

    The saved model is loaded from the existing project directory.
    The pipeline performs the preprocessing learned during training
    and generates churn predictions and probabilities.

    ### Main Features

    - Single customer prediction
    - Bulk CSV prediction
    - Churn probability estimation
    - Low, Medium and High risk grouping
    - Prediction report export
    - Analytics dashboard
    - Session prediction history

    ### Risk Categories

    - Low: Churn probability below 30%
    - Medium: Probability from 30% to below 60%
    - High: Probability of 60% or above

    These thresholds are application-defined risk bands, not
    independently validated business standards.

    ### Important

    Predictions are estimates from the trained model. They should
    not be interpreted as certainty about an individual customer.
    """)

    st.markdown("---")
    st.markdown("### Project Developed With")
    st.markdown("❤️ Python | Machine Learning | Streamlit")
