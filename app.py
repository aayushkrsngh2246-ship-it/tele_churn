"""Streamlit interface for the trained Telecom Customer Churn model.

Run after training: streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("best_churn_pipeline.joblib")

st.set_page_config(page_title="Telecom Customer Churn Predictor", page_icon="📡", layout="centered")
st.title("Telecom Customer Churn Predictor")
st.write("Enter a subscriber's account and service details to estimate churn risk.")

if not MODEL_PATH.is_file():
    st.error("Trained model file not found. Run `python train_model.py --data your_dataset.csv` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
model_name = bundle.get("model_name", "Trained classifier")
threshold = float(bundle.get("threshold", 0.42))
st.caption(f"Model: {model_name} | High-risk threshold: {threshold:.2f}")

with st.form("customer_form"):
    st.subheader("Customer information")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Has partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    with col2:
        online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.number_input("Monthly charges ($)", min_value=0.0, max_value=250.0, value=70.0, step=1.0)
        total_charges = st.number_input("Total charges ($)", min_value=0.0, max_value=20000.0, value=float(monthly_charges * tenure), step=10.0)

    submitted = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

if submitted:
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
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
        "TotalCharges": total_charges,
    }])

    probability = float(pipeline.predict_proba(customer)[0, 1])
    st.subheader("Prediction result")
    st.metric("Predicted churn probability", f"{probability * 100:.1f}%")
    st.progress(min(max(probability, 0.0), 1.0))

    if probability >= threshold:
        st.error("High churn risk — recommend proactive retention action.")
        st.markdown("**Suggested retention actions**")
        suggestions = []
        if contract == "Month-to-month":
            suggestions.append("Offer an incentive to move to a one-year contract.")
        if tenure < 12:
            suggestions.append("Use onboarding check-ins and early-tenure loyalty benefits.")
        if internet_service == "Fiber optic" and monthly_charges >= 70:
            suggestions.append("Review the value of the current plan and check service reliability.")
        if online_security == "No" or tech_support == "No":
            suggestions.append("Offer a trial of online security or priority technical support.")
        if payment_method == "Electronic check":
            suggestions.append("Encourage automatic bank transfer or card payment, where suitable.")
        if not suggestions:
            suggestions.append("Contact the customer, understand their concerns, and offer a suitable plan review.")
        for suggestion in suggestions:
            st.write(f"• {suggestion}")
    else:
        st.success("Low churn risk — continue the standard customer engagement plan.")

    st.info("This prediction is a decision-support estimate based on the IBM Telco training dataset; it is not a guarantee that a customer will leave.")
