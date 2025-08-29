import streamlit as st
import pandas as pd
import joblib

# --------------------------
# Load model + expected columns
# --------------------------
model = joblib.load("LogisticRegression.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("💳 Card Fraud Prediction by Shrushti💕")
st.markdown("Enter transaction details to check if it's Fraudulent or Legitimate")

# --------------------------
# Input fields (based on dataset features)
# --------------------------
# Example: card_transdata.csv usually has columns like:
# distance_from_home, distance_from_last_transaction,
# ratio_to_median_purchase_price, repeat_retailer,
# used_chip, used_pin_number, online_order, fraud

distance_from_home = st.number_input("Distance from Home", min_value=0.0, value=10.0)
distance_from_last_transaction = st.number_input("Distance from Last Transaction", min_value=0.0, value=5.0)
ratio_to_median_purchase_price = st.number_input("Ratio to Median Purchase Price", min_value=0.0, value=1.0)

repeat_retailer = st.selectbox("Repeat Retailer?", [0, 1])
used_chip = st.selectbox("Used Chip?", [0, 1])
used_pin_number = st.selectbox("Used PIN Number?", [0, 1])
online_order = st.selectbox("Online Order?", [0, 1])

# --------------------------
# Prediction
# --------------------------
if st.button("Predict"):
    raw_input = {
        "distance_from_home": distance_from_home,
        "distance_from_last_transaction": distance_from_last_transaction,
        "ratio_to_median_purchase_price": ratio_to_median_purchase_price,
        "repeat_retailer": repeat_retailer,
        "used_chip": used_chip,
        "used_pin_number": used_pin_number,
        "online_order": online_order
    }

    input_df = pd.DataFrame([raw_input])

    # Ensure all required columns exist
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.metric("Fraud Probability", f"{probability:.3f}")
    if prediction == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")
