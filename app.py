import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained XGBoost model
model = joblib.load("xgb_churn_model.pkl")

st.set_page_config(page_title="Telecom Churn Prediction", layout="centered")
st.title("📞 Telecom Customer Churn Prediction")
st.write("Predict if a customer is likely to churn based on their details.")

st.header("Customer Information")

# --- NUMERIC INPUTS ---
tenure = st.slider("Tenure (Months)", 0, 100, 12)
monthly_charges = st.slider("Monthly Charges ($)", 0.0, 500.0, 70.0)
total_charges = st.slider("Total Charges ($)", 0.0, 10000.0, 500.0)

# --- BINARY / BOOLEAN INPUTS ---
senior_citizen = st.radio("Senior Citizen?", ("No", "Yes"))
senior_citizen = 1 if senior_citizen == "Yes" else 0

# --- CATEGORICAL INPUTS ---
gender = st.radio("Gender", ("Female", "Male"))

contract = st.selectbox("Contract Type", ("Month-to-month", "One year", "Two year"))
internet_service = st.selectbox("Internet Service", ("DSL", "Fiber optic", "No"))
payment_method = st.selectbox("Payment Method", ("Electronic check", "Mailed check", 
                                                  "Bank transfer (automatic)", "Credit card (automatic)"))



# --- PREDICTION ---
if st.button("Predict Churn"):

    # Prepare input as DataFrame
    input_dict = {
        "tenure": [tenure],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges],
        "SeniorCitizen": [senior_citizen]
    }

    input_df = pd.DataFrame(input_dict)

    # --- Handle one-hot encoding for categorical variables ---
    cat_cols = {
        "gender": [gender],
        "Contract": [contract],
        "InternetService": [internet_service],
        "PaymentMethod": [payment_method]
    }

    for col, val in cat_cols.items():
        dummies = pd.get_dummies(val, prefix=col)
        input_df = pd.concat([input_df, dummies], axis=1)

    # --- Ensure all model features exist ---
    for feature in model.get_booster().feature_names:
        if feature not in input_df.columns:
            input_df[feature] = 0

    # --- Reorder columns to match model ---
    input_df = input_df[model.get_booster().feature_names]

    # Predict probability
    churn_prob = model.predict_proba(input_df)[:,1][0]
    threshold = 0.3  # tuned to reduce false negatives
    churn_pred = "Yes" if churn_prob >= threshold else "No"

    # Display results
    st.subheader("Prediction Results")
    st.write(f"**Churn Probability:** {churn_prob:.2f}")
    if churn_pred == "Yes":
        st.warning(f"**Predicted Churn:** {churn_pred}")
    else:
        st.success(f"**Predicted Churn:** {churn_pred}")
