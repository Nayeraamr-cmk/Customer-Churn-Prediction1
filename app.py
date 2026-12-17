
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "best_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Please upload best_model.pkl to GitHub."
        )
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error type: {type(e).__name__}")
    st.error(f"Full error: {repr(e)}")
    st.exception(e)
    st.stop()

st.title("📡 Telco Customer Churn Prediction")
st.write(
    "Enter the customer's account and service details "
    "to estimate churn risk."
)

with st.form("customer_form"):

    st.subheader("Customer information")

    c1, c2 = st.columns(2)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])

        senior = st.selectbox(
            "Senior citizen?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox("Has partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])

        tenure = st.slider("Tenure (months)", 0, 72, 12)

        phone = st.selectbox("Phone service", ["Yes", "No"])

        multiple = st.selectbox(
            "Multiple lines",
            ["No", "Yes", "No phone service"]
        )

        internet = st.selectbox(
            "Internet service",
            ["DSL", "Fiber optic", "No"]
        )

    with c2:
        security = st.selectbox(
            "Online security",
            ["Yes", "No", "No internet service"]
        )

        backup = st.selectbox(
            "Online backup",
            ["Yes", "No", "No internet service"]
        )

        device = st.selectbox(
            "Device protection",
            ["Yes", "No", "No internet service"]
        )

        tech = st.selectbox(
            "Tech support",
            ["Yes", "No", "No internet service"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        movies = st.selectbox(
            "Streaming movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless billing",
            ["Yes", "No"]
        )

    payment = st.selectbox(
        "Payment method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input(
        "Monthly charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

    total = st.number_input(
        "Total charges ($)",
        min_value=0.0,
        max_value=10000.0,
        value=float(monthly * tenure),
        step=10.0
    )

    submitted = st.form_submit_button(
        "Predict churn",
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
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    try:
        prediction = int(model.predict(customer)[0])
        probability = float(model.predict_proba(customer)[0, 1])

        st.subheader("Prediction result")

        if prediction == 1:
            st.error(
                "⚠️ This customer is at risk of leaving (Churn = Yes)."
            )
        else:
            st.success(
                "✅ This customer is likely to stay (Churn = No)."
            )

        st.metric(
            "Estimated churn probability",
            f"{probability:.1%}"
        )

        st.caption(
            "This is a machine-learning estimate, not a guarantee. "
            "Use it to prioritize customer-retention outreach."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

    
      
